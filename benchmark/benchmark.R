## Benchmark of the CBA learner against 3 other learners on 2 data sets.
## Run from the root of the repo: Rscript benchmark/benchmark.R
library(mlr3)
library(mlr3learners)
library(mlr3tuning)
library(mlr3arulesCBA)
library(ggplot2)
lgr::get_logger("mlr3")$set_threshold("warn")
lgr::get_logger("bbotk")$set_threshold("warn")
set.seed(1)

## two classification data sets with only numeric features
## (sonar: 2 classes, 208 rows, 60 features; wine: 3 classes, 178 rows, 13 features)
task_list <- list(tsk("sonar"), tsk("wine"))

## nearest neighbors, number of neighbors chosen between 1 and 30
## with an internal 3-fold cross-validation
knn_tuned <- auto_tuner(
  tuner = tnr("grid_search"),
  learner = lrn("classif.kknn", k = to_tune(1, 30)),
  resampling = rsmp("cv", folds = 3),
  measure = msr("classif.ce"))
knn_tuned$id <- "nearest_neighbors"

cba <- lrn("classif.cba")
cba$id <- "CBA (arulesCBA)"
glmnet <- lrn("classif.cv_glmnet")
glmnet$id <- "cv_glmnet"
featureless <- lrn("classif.featureless")
featureless$id <- "featureless"
learner_list <- list(cba, featureless, glmnet, knn_tuned)

design <- benchmark_grid(
  tasks = task_list,
  learners = learner_list,
  resamplings = rsmp("cv", folds = 5))
bench_result <- benchmark(design)

## one error rate per data set, learner and test fold
score_dt <- bench_result$score(msr("classif.ce"))
score_dt <- score_dt[, .(task_id, learner_id, iteration, classif.ce)]
data.table::fwrite(score_dt, "benchmark/benchmark_results.csv")

## mean +/- sd per learner, printed in the console
print(score_dt[, .(
  mean_error = mean(classif.ce),
  sd_error = sd(classif.ce)
), by = .(task_id, learner_id)][order(task_id, mean_error)])

gg <- ggplot(score_dt, aes(x = classif.ce, y = learner_id)) +
  geom_point(shape = 1, size = 2) +
  facet_grid(. ~ task_id, labeller = label_both, scales = "free_x") +
  scale_x_continuous("Test error rate (5-fold cross-validation)") +
  scale_y_discrete("Algorithm") +
  theme_bw()
ggsave("benchmark/benchmark.png", gg, width = 8, height = 3, dpi = 120)
