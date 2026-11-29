# mlr3arulesCBA

[![R-CMD-check](https://github.com/anasben0/MLR3-arulesCBA/actions/workflows/check.yaml/badge.svg)](https://github.com/anasben0/MLR3-arulesCBA/actions/workflows/check.yaml)

An [mlr3](https://mlr3.mlr-org.com/) learner for **CBA** (Classification Based on Association rules, Liu et al. 1998),
using the implementation from the [arulesCBA](https://github.com/mhahsler/arulesCBA) package.

The idea of CBA: numeric features are discretized, then `apriori` mines rules
like `{V11=[0.2,Inf], V45=[0.3,Inf]} => {Class=M}`. The rules are sorted by
confidence/support and pruned, and a new observation gets the class of the
first rule it matches (or a default class if none matches). The nice thing is
that the model is a readable list of rules.

## Installation

```r
if(!requireNamespace("remotes"))install.packages("remotes")
remotes::install_github("anasben0/MLR3-arulesCBA")
```

## Usage

```r
library(mlr3arulesCBA)
iris.task = mlr3::tsk("iris")
cba.learner = mlr3::lrn("classif.cba", supp = 0.05, conf = 0.8)
is.train = seq_len(iris.task$nrow) %% 2 == 1
cba.learner$train(iris.task, row_ids = which(is.train))
iris.pred = cba.learner$predict(iris.task, row_ids = which(!is.train))
iris.pred$score(mlr3::msr("classif.ce"))
## look at the rules that were learned
arules::inspect(cba.learner$model$rules)
```

Hyperparameters (all passed to `arulesCBA::CBA()`):

| name | default | meaning |
|---|---|---|
| `supp` | 0.1 | minimum support of a rule |
| `conf` | 0.5 | minimum confidence of a rule |
| `maxlen` | 5 | maximum number of items in a rule |
| `pruning` | `"M1"` | pruning strategy (`"M1"` or `"M2"`) |
| `disc.method` | `"mdlp"` | discretization of numeric features |

Only `predict_type = "response"` is available (CBA uses the first matching
rule, so there are no probabilities).

## Benchmark

The script [benchmark/benchmark.R](benchmark/benchmark.R) compares 4 learners
with 5-fold cross-validation on 2 classification data sets (`sonar`: 2 classes,
60 features; `wine`: 3 classes, 13 features):

- `CBA (arulesCBA)`: this package, default hyperparameters,
- `featureless`: always predicts the most frequent class (baseline),
- `cv_glmnet`: linear model with L1 penalty chosen by internal CV,
- `nearest_neighbors`: kknn, number of neighbors between 1 and 30 chosen with `auto_tuner` (grid search, internal 3-fold CV).

![benchmark](benchmark/benchmark.png)

Mean test error rate over the 5 folds:

| data | CBA | featureless | cv_glmnet | nearest neighbors |
|---|---|---|---|---|
| sonar | 0.255 | 0.467 | 0.260 | 0.125 |
| wine | 0.062 | 0.600 | 0.023 | 0.051 |

**Does CBA learn something non-trivial in both data sets?** Yes. On both data
sets every fold of CBA is way better than featureless (sonar: about 25% vs
47% error, wine: about 6% vs 60%). So the rules really capture some
structure in the data, it is not just predicting the majority class.

**Is CBA as good as the linear model and nearest neighbors?** Not really, but
it is close in some cases. On sonar CBA is basically the same as cv_glmnet
(0.255 vs 0.260), but nearest neighbors is clearly better (0.125), probably
because sonar has 60 continuous features that are correlated and the
discretization loses information. On wine CBA (0.062) is a bit worse than
nearest neighbors (0.051) and cv_glmnet (0.023), but the folds overlap a lot so
the difference is small with only 178 rows. In short, CBA is competitive but
not the best, and its advantage is more that the model is interpretable
(a short list of if-then rules) than raw accuracy. We used the default
hyperparameters; tuning `supp` and `conf` could probably improve it a bit.

## Related work

- Course wiki with the other learners made by students: https://github.com/tdhock/2026-01-aa-grande-echelle/wiki/projets
- [arulesCBA](https://github.com/mhahsler/arulesCBA) ([CRAN](https://cran.r-project.org/package=arulesCBA)), the package used for train (`arulesCBA::CBA()`) and predict.
- [mlr3extralearners](https://github.com/mlr-org/mlr3extralearners), where this learner could be added.
