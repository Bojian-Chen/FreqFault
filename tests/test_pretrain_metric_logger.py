import csv
import os
import tempfile
import unittest

from trainer.pretraining_trainer import _PretrainMetricLogger


class PretrainMetricLoggerTest(unittest.TestCase):
    def test_writes_batch_epoch_logs_and_plot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            logger = _PretrainMetricLogger(temp_dir, "timefreq")
            logger.log_batch(1, 1, 1, 1.25, 0.001)
            logger.log_batch(2, 1, 2, 0.75, 0.0005)
            logger.log_epoch(1, 2, 1.0, 0.8)

            with open(
                os.path.join(temp_dir, "batch_loss.csv"),
                newline="",
                encoding="utf-8",
            ) as file:
                batch_rows = list(csv.DictReader(file))
            with open(
                os.path.join(temp_dir, "epoch_loss.csv"),
                newline="",
                encoding="utf-8",
            ) as file:
                epoch_rows = list(csv.DictReader(file))

            self.assertEqual(len(batch_rows), 2)
            self.assertEqual(batch_rows[-1]["global_step"], "2")
            self.assertEqual(batch_rows[-1]["batch"], "2")
            self.assertAlmostEqual(float(batch_rows[-1]["loss"]), 0.75)
            self.assertEqual(len(epoch_rows), 1)
            self.assertAlmostEqual(float(epoch_rows[0]["val_loss"]), 0.8)
            self.assertTrue(
                os.path.isfile(
                    os.path.join(temp_dir, "pretrain_loss_curve.png")
                )
            )


if __name__ == "__main__":
    unittest.main()
