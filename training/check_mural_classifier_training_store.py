"""Exercise migration, stale-training rejection and restart without opening the user's store."""

import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import numpy as np

from mural_classifier_memory import CorrectionMemory


def check(path):
    vector = np.arange(512, dtype=np.float32)
    logits = np.arange(5, dtype=np.float32)
    with closing(sqlite3.connect(path)) as old:
        old.execute('''CREATE TABLE corrections(checkpoint TEXT NOT NULL, sample_key TEXT NOT NULL,
            image_key TEXT, label TEXT, embedding BLOB, PRIMARY KEY(checkpoint,sample_key)) WITHOUT ROWID''')
        old.execute('INSERT INTO corrections VALUES (?,?,?,?,?)', ('five', 'legacy', None, 'A', None))
        old.commit()

    with closing(CorrectionMemory(path)) as first, closing(CorrectionMemory(path)) as second:
        assert first.load_head('five', 'ridge') == (0, None)
        assert first.needs_training_data('five', 'legacy', 'A')
        assert not first.backfill_training('five', 'legacy', 'wrong', vector, logits)
        assert first.backfill_training('five', 'legacy', 'A', vector, logits)
        assert not first.backfill_training('five', 'legacy', 'A', vector, logits)
        initial, examples = second.training_snapshot('five')
        assert initial > 0 and len(examples) == 1
        assert examples[0].label == 'A' and examples[0].sample_key == 'legacy'
        assert np.allclose(np.linalg.norm(examples[0].embedding), 1)
        assert np.array_equal(examples[0].base_logits, logits)
        assert first.publish_head('five', 'ridge', initial, b'initial')
        assert second.load_head('five', 'ridge') == (initial, b'initial')
        assert second.load_head('four', 'ridge') == (0, None)
        assert second.load_head('five', 'alternate') == (initial, None)

        assert second.learn('five', 'new', 'tile', vector, 'B', base_logits=logits)
        assert not second.learn('five', 'new', 'tile', vector, 'B', base_logits=logits)
        after_add, examples = first.training_snapshot('five')
        assert after_add > initial and len(examples) == 2
        assert not first.publish_head('five', 'ridge', initial, b'stale')
        assert first.load_head('five', 'ridge') == (after_add, None)
        assert second.learn('five', 'new', 'tile', vector, 'C', base_logits=logits)
        current, examples = first.training_snapshot('five')
        assert current > after_add and [sample.label for sample in examples] == ['A', 'C']
        assert not first.backfill_training('five', 'new', 'B', vector, logits)
        barrier = Barrier(2)

        def publish(store, candidate):
            barrier.wait()
            return store.publish_head('five', 'ridge', current, candidate)

        with ThreadPoolExecutor(2) as executor:
            a = executor.submit(publish, first, b'candidate-a')
            b = executor.submit(publish, second, b'candidate-b')
            a_won, b_won = a.result(), b.result()
        assert a_won != b_won
        winner = b'candidate-a' if a_won else b'candidate-b'
        assert first.load_head('five', 'ridge') == (current, winner)
        assert second.publish_head('five', 'ridge', current, winner)
        assert not first.invalidate_head('five', 'ridge', current - 1, winner)
        assert not first.invalidate_head('five', 'ridge', current, b'different')
        assert first.invalidate_head('five', 'ridge', current, winner)
        assert second.publish_head('five', 'ridge', current, b'repaired')
        assert not first.invalidate_head('five', 'ridge', current, winner)
        # A previously running/legacy app can update only the original table.
        with closing(sqlite3.connect(path)) as old:
            old.execute("UPDATE corrections SET label=NULL, embedding=NULL WHERE sample_key='new'")
            old.commit()
        after_old, examples = second.training_snapshot('five')
        assert after_old > current and [sample.label for sample in examples] == ['A']
        assert first.load_head('five', 'ridge') == (after_old, None)
        assert not first.backfill_training('five', 'new', 'C', vector, logits)

        # A crash writing supervised data must roll back its label, revision and logits together.
        with closing(sqlite3.connect(path)) as fault:
            fault.execute('''CREATE TRIGGER fail_logits BEFORE INSERT ON correction_logits
                BEGIN SELECT RAISE(ABORT,'test'); END''')
        try:
            first.learn('five', 'failed', 'tile', vector, 'C', base_logits=logits)
            raise AssertionError('Expected simulated write failure')
        except sqlite3.IntegrityError:
            pass
        assert not first.contains('five', 'failed') and first.training_revision('five') == after_old
        assert first.publish_head('five', 'ridge', after_old, b'after withdrawal')

    with closing(CorrectionMemory(path)) as reopened:
        assert reopened.load_head('five', 'ridge') == (after_old, b'after withdrawal')
        assert not reopened.needs_training_data('five', 'new', 'C')
        assert reopened.forget('five', 'legacy')
        revision, samples = reopened.training_snapshot('five')
        assert revision > after_old and not samples and reopened.load_head('five', 'ridge') == (revision, None)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder) / 'corrections.sqlite3')
    print('Verified migration, optional backfill, checkpoint and recipe isolation, competing publishers, '
          'legacy edits, atomic rollback, withdrawal and restart.')
