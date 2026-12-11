## Benchmark for the classif.cba learner of mlr3extralearners (PR #634).
## Needs mlr3extralearners installed from the classif_cba branch:
## remotes::install_github("anasben0/mlr3extralearners@classif_cba")
## Run from the root of the repo: Rscript benchmark/pr_mlr3extralearners.R
library(mlr3extralearners)  # classif.cba
library(mlr3learners)  # classif.kknn and classif.cv_glmnet
lgr::get_logger("mlr3")$set_threshold("warn")
lgr::get_logger("bbotk")$set_threshold("warn")
set.seed(1)

n.folds = 5
n.inner.folds = 3
max.neighbors = 30
supp.tune.grid = c(0.05, 0.1, 0.2, 0.3)
error.measure = mlr3::msr("classif.ce")
task.list = lapply(c("sonar", "wine"), mlr3::tsk)

######## 1. test error of all learners (5-fold cross-validation)

cba.tuned = mlr3tuning::auto_tuner(
  tuner = mlr3tuning::tnr("grid_search"),
  learner = mlr3::lrn("classif.cba", supp = paradox::to_tune(supp.tune.grid)),
  resampling = mlr3::rsmp("cv", folds = n.inner.folds),
  measure = error.measure)
knn.tuned = mlr3tuning::auto_tuner(
  tuner = mlr3tuning::tnr("grid_search"),
  learner = mlr3::lrn(
    "classif.kknn", k = paradox::to_tune(1, max.neighbors)),
  resampling = mlr3::rsmp("cv", folds = n.inner.folds),
  measure = error.measure)

## named list: the name of each element is the id shown on the plot
learner.list = list(
  "cba (default)" = mlr3::lrn("classif.cba"),
  "cba (auto_tuner supp)" = cba.tuned,
  featureless = mlr3::lrn("classif.featureless"),
  cv_glmnet = mlr3::lrn("classif.cv_glmnet"),
  "kknn (auto_tuner k)" = knn.tuned)
for(learner.name in names(learner.list)){
  learner.list[[learner.name]]$id = learner.name
}
bench.design = mlr3::benchmark_grid(
  tasks = task.list,
  learners = learner.list,
  resamplings = mlr3::rsmp("cv", folds = n.folds))
bench.result = mlr3::benchmark(bench.design, store_models = TRUE)
test.error.dt = bench.result$score(error.measure)[
  , .(task_id, learner_id, iteration, classif.ce)]
data.table::fwrite(test.error.dt, "benchmark/pr_test_error.csv")
print(test.error.dt[, .(
  mean_error = mean(classif.ce), sd_error = stats::sd(classif.ce)
), by = .(task_id, learner_id)][order(task_id, mean_error)])
print(mlr3tuning::extract_inner_tuning_results(bench.result)[
  , .(task_id, learner_id, iteration, supp, k)])

test.error.plot = ggplot2::ggplot(
  test.error.dt,
  ggplot2::aes(x = classif.ce, y = learner_id)) +
  ggplot2::geom_point(shape = 1, size = 3) +
  ggplot2::facet_grid(
    . ~ task_id, labeller = ggplot2::label_both, scales = "free_x") +
  ggplot2::scale_x_continuous(paste0(
    "Test error rate (", n.folds, "-fold cross-validation)")) +
  ggplot2::scale_y_discrete("Learner") +
  ggplot2::theme_bw(base_size = 14)
ggplot2::ggsave(
  "benchmark/pr_test_error.png", test.error.plot,
  width = 9, height = 3.5, dpi = 150)

######## 2. subtrain/validation error curves for regularization params

## each fold of a cross-validation gives one subtrain set (train part)
## and one validation set (test part)
subtrain.measure = mlr3::msr("classif.ce", predict_sets = "train")
subtrain.measure$id = "subtrain"
validation.measure = mlr3::msr("classif.ce", predict_sets = "test")
validation.measure$id = "validation"
param.grid.list = list(
  supp = c(0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
  maxlen = 2:6)
curve.dt.list = list()
for(task.obj in task.list){
  valid.cv = mlr3::rsmp("cv", folds = n.inner.folds)$instantiate(task.obj)
  for(param.name in names(param.grid.list)){
    for(param.value in param.grid.list[[param.name]]){
      cba.learner = mlr3::lrn("classif.cba")
      cba.learner$predict_sets = c("train", "test")
      cba.learner$param_set$values[[param.name]] = param.value
      resample.result = mlr3::resample(task.obj, cba.learner, valid.cv)
      fold.score.dt = resample.result$score(
        list(subtrain.measure, validation.measure))
      curve.key = paste(task.obj$id, param.name, param.value)
      curve.dt.list[[curve.key]] = data.table::data.table(
        task_id = task.obj$id,
        param_name = param.name,
        param_value = param.value,
        fold = fold.score.dt$iteration,
        subtrain = fold.score.dt$subtrain,
        validation = fold.score.dt$validation)
    }
  }
}
curve.wide.dt = data.table::rbindlist(curve.dt.list)
curve.dt = data.table::melt(
  curve.wide.dt,
  measure.vars = c("subtrain", "validation"),
  variable.name = "set", value.name = "error")
data.table::fwrite(curve.dt, "benchmark/pr_subtrain_validation.csv")
curve.mean.dt = curve.dt[, .(
  mean_error = mean(error), sd_error = stats::sd(error)
), by = .(task_id, param_name, param_value, set)]
print(curve.mean.dt)

## one figure per regularization param, one panel per data set
for(param.name in names(param.grid.list)){
  param.mean.dt = curve.mean.dt[param_name == param.name]
  ## supp values are spread on a log scale
  x.scale = if(param.name == "supp"){
    ggplot2::scale_x_log10(param.name)
  }else{
    ggplot2::scale_x_continuous(param.name)
  }
  curve.plot = ggplot2::ggplot(
    param.mean.dt,
    ggplot2::aes(x = param_value, y = mean_error, color = set)) +
    ggplot2::geom_ribbon(
      ggplot2::aes(
        ymin = mean_error - sd_error, ymax = mean_error + sd_error,
        fill = set),
      alpha = 0.2, color = NA) +
    ggplot2::geom_line(linewidth = 1) +
    ggplot2::geom_point(size = 2) +
    ggplot2::facet_grid(
      . ~ task_id, labeller = ggplot2::label_both) +
    ggplot2::scale_color_manual(
      values = c(subtrain = "#1b9e77", validation = "#7570b3")) +
    ggplot2::scale_fill_manual(
      values = c(subtrain = "#1b9e77", validation = "#7570b3")) +
    x.scale +
    ggplot2::scale_y_continuous(paste0(
      "Error rate (mean +/- sd over ", n.inner.folds, " folds)")) +
    ggplot2::theme_bw(base_size = 14)
  ggplot2::ggsave(
    paste0("benchmark/pr_curve_", param.name, ".png"), curve.plot,
    width = 9, height = 3.5, dpi = 150)
}
