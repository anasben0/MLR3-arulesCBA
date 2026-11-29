test_that("train and predict on iris gives good predictions", {
  iris.task = mlr3::tsk("iris")
  cba.learner = LearnerClassifCBA$new()
  is.train = seq_len(iris.task$nrow) %% 2 == 1
  test.ids = which(!is.train)
  cba.learner$train(iris.task, row_ids = which(is.train))
  expect_s3_class(cba.learner$model, "CBA")
  iris.pred = cba.learner$predict(iris.task, row_ids = test.ids)
  expect_s3_class(iris.pred, "PredictionClassif")
  expect_equal(length(iris.pred$response), length(test.ids))
  expect_true(all(iris.pred$response %in% iris.task$class_names))
  # iris is easy, the rules should make few mistakes
  max.iris.error = 0.15
  expect_lt(iris.pred$score(mlr3::msr("classif.ce")), max.iris.error)
})

test_that("hyperparameters are used and two-class task works", {
  sonar.task = mlr3::tsk("sonar")
  min.support = 0.05
  cba.learner = mlr3::lrn(
    "classif.cba", supp = min.support, conf = 0.8, pruning = "M2")
  expect_equal(cba.learner$param_set$values$supp, min.support)
  cba.learner$train(sonar.task)
  sonar.pred = cba.learner$predict(sonar.task)
  expect_setequal(levels(sonar.pred$response), sonar.task$class_names)
  # better than always predicting the majority class (error 0.47)
  max.sonar.error = 0.4
  expect_lt(sonar.pred$score(mlr3::msr("classif.ce")), max.sonar.error)
})
