## Benchmark of the CBA learner against 3 other learners on 2 data sets.
## Run from the root of the repo: Rscript benchmark/benchmark.R
## these two packages register learners in the mlr3 dictionary
library(mlr3arulesCBA)  # classif.cba
library(mlr3learners)  # classif.kknn and classif.cv_glmnet
lgr::get_logger("mlr3")$set_threshold("warn")
lgr::get_logger("bbotk")$set_threshold("warn")
set.seed(1)

n.folds = 5
n.inner.folds = 3
max.neighbors = 30
error.measure = mlr3::msr("classif.ce")

## two classification data sets with only numeric features
## sonar: 2 classes, 208 rows, 60 features
## wine: 3 classes, 178 rows, 13 features
task.list = lapply(c("sonar", "wine"), mlr3::tsk)

## nearest neighbors, number of neighbors chosen between 1 and max.neighbors
## with an internal cross-validation
knn.learner = mlr3tuning::auto_tuner(
  tuner = mlr3tuning::tnr("grid_search"),
  learner = mlr3::lrn(
    "classif.kknn", k = paradox::to_tune(1, max.neighbors)),
  resampling = mlr3::rsmp("cv", folds = n.inner.folds),
  measure = error.measure)

## named list: the name of each element is the id shown on the plot
learner.list = list(
  "CBA (arulesCBA)" = mlr3::lrn("classif.cba"),
  featureless = mlr3::lrn("classif.featureless"),
  cv_glmnet = mlr3::lrn("classif.cv_glmnet"),
  nearest_neighbors = knn.learner)
for(learner.name in names(learner.list)){
  learner.list[[learner.name]]$id = learner.name
}

bench.design = mlr3::benchmark_grid(
  tasks = task.list,
  learners = learner.list,
  resamplings = mlr3::rsmp("cv", folds = n.folds))
bench.result = mlr3::benchmark(bench.design)

## one error rate per data set, learner and test fold
score.all.dt = bench.result$score(error.measure)
fold.error.dt = score.all.dt[
  , .(task_id, learner_id, iteration, classif.ce)]
data.table::fwrite(fold.error.dt, "benchmark/benchmark_results.csv")

## mean and sd of the error per data set and learner
error.stats.dt = fold.error.dt[, .(
  mean_error = mean(classif.ce),
  sd_error = stats::sd(classif.ce)
), by = .(task_id, learner_id)]
print(error.stats.dt[order(task_id, mean_error)])

error.plot = ggplot2::ggplot(
  fold.error.dt,
  ggplot2::aes(x = classif.ce, y = learner_id)) +
  ggplot2::geom_point(shape = 1, size = 3) +
  ggplot2::facet_grid(
    . ~ task_id, labeller = ggplot2::label_both, scales = "free_x") +
  ggplot2::scale_x_continuous(paste0(
    "Taux d'erreur de test (validation croisée à ", n.folds, " blocs)")) +
  ggplot2::scale_y_discrete("Algorithme") +
  ggplot2::theme_bw(base_size = 14)
ggplot2::ggsave(
  "benchmark/benchmark.png", error.plot, width = 9, height = 3.5, dpi = 150)
