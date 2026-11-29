# mlr3arulesCBA news and updates

## 0.1.0

* First version: `LearnerClassifCBA` (`lrn("classif.cba")`), a classification learner
  that calls `arulesCBA::CBA()` for training and `predict()` for prediction.
  Hyperparameters `supp`, `conf`, `maxlen`, `pruning` and `disc.method`.
* Tests with testthat, GitHub Actions R CMD check, and a benchmark script
  comparing CBA with featureless, cv_glmnet and nearest neighbors.
