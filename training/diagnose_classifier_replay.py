"""Isolate checkpoint, mask source and feedback on the historical west-pilot cases."""

import contextlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_app import DEFAULT_CLASSIFIER, SAM2MuralApp
from training.evaluate_mural import file_digest, load_segmenter
from training.evaluate_west_classifier import LABELS, metrics
from training.evaluate_west_pilot import load_tiles
from training.finetune_mural import write_json


ROOT = Path('train_logs/mural_classifier_diagnosis')
WEST = Path('train_logs/west_pilot_01')
SOURCES = ('manual','gui_1','gui_3')
STAGES = ('network', 'no_feedback', 'gui')


class Trace:
    def __init__(self, checkpoint):
        app = SAM2MuralApp.__new__(SAM2MuralApp)
        app.cls_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        app._load_disease_classifier(checkpoint)
        if app.cls_model is None:
            raise RuntimeError(f'Could not load {checkpoint}')
        self.app = app
        self.raw = self.before = self.after = None
        self.feedback = app.apply_classifier_feedback
        app.apply_classifier_feedback = self.trace_feedback
        app.cls_model.register_forward_hook(self.trace_network)

    def trace_network(self, module, inputs, logits):
        self.raw = logits[0].softmax(dim=0).detach().cpu().clone()

    def trace_feedback(self, probabilities, mask):
        self.before = probabilities.detach().cpu().clone()
        adjusted = self.feedback(probabilities, mask)
        self.after = adjusted.detach().cpu().clone()
        return adjusted

    def prediction(self, mask, points, labels):
        if not mask.any():
            return dict.fromkeys(STAGES), False
        self.raw = self.before = self.after = None
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.app.auto_predict_disease_type(mask, points=points, labels=labels)
        if result is None or any(p is None for p in (self.raw,self.before,self.after)):
            raise RuntimeError('Classification did not reach the production network and postprocessing')
        values = {stage:self.app.idx_to_class[int(probabilities.argmax())]
                  for stage,probabilities in zip(STAGES,(self.raw,self.before,self.after))}
        if result[0] != values['gui']:
            raise ValueError('GUI decision differs from the traced final probabilities')
        return values, not torch.equal(self.before,self.after)


def compare(rows, old, new):
    changed = [r for r in rows if r[old] != r[new]]
    return dict(changed=len(changed), helped=sum(r[new]==r['truth'] for r in changed),
                harmed=sum(r[old]==r['truth'] for r in changed),
                different_but_both_wrong=sum(r[new]!=r['truth'] and r[old]!=r['truth'] for r in changed))


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    reference_path = WEST/'current_gui.json'
    reference = json.loads(reference_path.read_bytes())
    entries, files = load_tiles()
    if reference['images'] != files:
        raise ValueError('Pilot images or reference polygons changed')
    weights = Path('mural_dataset/trained_sam2_model_best.pth')
    if file_digest(weights)!=reference['sha256']['finetuned']:
        raise ValueError('Prompted segmentation checkpoint differs')
    segmenter = load_segmenter(weights)
    references = {(r['image'],tuple(r['shape_indices']),r['clicks']):r
                  for r in reference['finetuned']['instances']}
    feedback = Path('classifier_feedback.jsonl')
    paths = {'default':Path(DEFAULT_CLASSIFIER),'legacy':Path('checkpoints/disease_classifier.pth')}
    archives = {'default':WEST/'east_five_class.json','legacy':WEST/'classification.json'}
    provenance_files = [reference_path, weights, feedback, Path('mural_app.py'), *paths.values(), *archives.values()]
    digests = {str(p):file_digest(p) for p in provenance_files}
    archives_by_id, prior = {}, {}
    for name,p in archives.items():
        d = json.loads(p.read_bytes())
        if (d['classifier_sha256']!=file_digest(paths[name]) or d['segmenter_sha256']!=file_digest(weights)
                or d['pilot_reference_sha256']!=file_digest(reference_path)):
            raise ValueError(f'Archived classifier run identity differs: {p}')
        prior[name] = d['feedback_sha256']
        archives_by_id[name] = {(r['image'],tuple(r['shape_indices'])):r for r in d['instances']}
    traces = {k:Trace(p) for k,p in paths.items()}
    rows = []
    for path,samples in entries.items():
        rgb = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        segmenter.predictor.set_image(rgb)
        for trace in traces.values():
            trace.app.original_image = rgb
        for indices,sample in samples:
            gt,_,_ = sample.tensors(1,False)
            for source in SOURCES:
                mask,points,labels = gt,None,None
                if source!='manual':
                    clicks = int(source[-1])
                    _,points,labels = sample.tensors(clicks,False)
                    pred,_,_ = segmenter.predictor.predict(np.asarray(points),np.asarray(labels),multimask_output=False)
                    mask = segmenter.postprocess_point_mask(pred[0],sample.size,points,labels)
                    ref = references[path.name,tuple(indices),clicks]
                    if points != [tuple(p) for p in ref['points']] or ref['labels']!=labels:
                        raise ValueError(f'Prompt mismatch on {path.name}/{indices}/{source}')
                    iou = np.count_nonzero(mask & gt)/np.count_nonzero(mask | gt)
                    if not np.isclose(iou,ref['gui']['iou'],atol=1e-7,rtol=0):
                        raise ValueError(f'Segmentation mismatch on {path.name}/{indices}/{source}')
                r = dict(image=path.name,shape_indices=indices,truth=LABELS[sample.name],source=source)
                for name,trace in traces.items():
                    historical = archives_by_id[name][path.name,tuple(indices)]
                    if historical['truth']!=r['truth']:
                        raise ValueError('Reference classes or row identifiers differ')
                    r[f'{name}_archived']=historical[source]
                    predictions, changed_probabilities = trace.prediction(mask,points,labels)
                    r.update({f'{name}_{k}':v for k,v in predictions.items()})
                    r[f'{name}_feedback_changed_probs']=changed_probabilities
                rows.append(r)
    by_source = {}
    for source in SOURCES:
        subset=[r for r in rows if r['source']==source]
        by_source[source]={}
        for name in traces:
            kinds = ('archived',*STAGES)
            by_source[source][name] = dict(
                metrics={k:metrics(subset,f'{name}_{k}') for k in kinds},
                feedback_changed_probabilities=sum(r[f'{name}_feedback_changed_probs'] for r in subset),
                network_to_no_feedback=compare(subset,f'{name}_network',f'{name}_no_feedback'),
                no_feedback_to_gui=compare(subset,f'{name}_no_feedback',f'{name}_gui'),
                archived_to_no_feedback=compare(subset,f'{name}_archived',f'{name}_no_feedback'),
                archived_to_gui=compare(subset,f'{name}_archived',f'{name}_gui'))
    if any(file_digest(p)!=digests[str(p)] for p in [feedback,*paths.values(), *archives.values(), reference_path]):
        raise ValueError('Feedback, classifier, or archived data changed during replay')
    ROOT.mkdir(parents=True,exist_ok=True)
    write_json(ROOT/'west_paired_replay.json',dict(
        protocol='Three paired mask sources on the same west pilot targets. Network is raw CNN output; '
                 'no_feedback is the GUI distribution after prompt/shape adjustment, before feedback voting. '
                 'GUI is the live classifier decision. Historical old four-class checkpoint has known training overlap.',
        inputs=digests, archive_feedback_sha256=prior, images=files, cases_per_source=len(rows)//len(SOURCES),
        mapping={name:t.app.cls_class_to_idx for name,t in traces.items()}, summaries=by_source, cases=rows))
    for source,d in by_source.items():
        for name,record in d.items():
            print(source,name,{k:v['correct'] for k,v in record['metrics'].items()},record['no_feedback_to_gui'])


if __name__=='__main__':
    main()
