# dataset: add opt-in ESC50.v2 and UrbanSound8k.v2 classification tasks

These beta tasks use the fold column in the current dataset revisions. ESC50.v2 holds out each of five folds. UrbanSound8k.v2 holds out each of ten. Both sample eight training clips per label and report mean fold accuracy.

The existing tasks keep their names and scoring. No task is superseded and no benchmark list changes. The new tasks still use few-shot training, so comparisons with full-training results require care. Some source IDs occur in several supplied folds under different labels in both datasets.

The original collection dates are inherited from the earlier task definitions and need review. The [UrbanSound8K authors](https://urbansounddataset.weebly.com/) and [ESC-50 release](https://github.com/karolpiczak/ESC-50#license) identify CC BY-NC 3.0. The UrbanSound8K mirror lists CC BY-NC 4.0, and legacy MTEB metadata lists CC BY-NC-SA 3.0 for both. The new metadata follows the authors. No recordings are added.

Tested both task registrations, the shared evaluator, metadata checks, and ordered support/test manifests across 11 seeds. Requires the predefined-fold evaluator change.
