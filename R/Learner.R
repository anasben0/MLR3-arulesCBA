#' @title Classification Based on Association Rules (CBA) Learner
#'
#' @description
#' Classification learner for the CBA algorithm (Liu et al., 1998).
#' Training calls [arulesCBA::CBA()]: numeric features are first discretized,
#' then class association rules are mined with apriori and pruned.
#' Prediction calls `predict()` on the fitted CBA model, which uses the first
#' rule that matches each observation (or the default class if no rule matches).
#'
#' Only `predict_type = "response"` is supported, because CBA classifies with
#' the first matching rule and does not give class probabilities.
#'
#' @section Hyperparameters:
#' \describe{
#'   \item{`supp`}{Minimum support of the mined rules (default 0.1).}
#'   \item{`conf`}{Minimum confidence of the mined rules (default 0.5).}
#'   \item{`maxlen`}{Maximum number of items in a rule, including the class
#'     (default 5).}
#'   \item{`pruning`}{Pruning strategy, `"M1"` or `"M2"` (default `"M1"`).}
#'   \item{`disc.method`}{Discretization method for numeric features
#'     (default `"mdlp"`, a supervised method).}
#' }
#'
#' @references
#' Liu, B., Hsu, W. and Ma, Y. (1998). Integrating Classification and
#' Association Rule Mining. KDD'98, 80-86.
#'
#' @examples
#' task = mlr3::tsk("iris")
#' learner = LearnerClassifCBA$new()
#' learner$param_set$values$supp = 0.05
#' is.train = seq_len(task$nrow) %% 2 == 1
#' learner$train(task, row_ids = which(is.train))
#' prediction = learner$predict(task, row_ids = which(!is.train))
#' prediction$score(mlr3::msr("classif.ce"))
#' # the learner is also available from the mlr3 dictionary
#' mlr3::lrn("classif.cba")
#'
#' @rdname Learner
#' @export
LearnerClassifCBA = R6::R6Class(
  "LearnerClassifCBA",
  inherit = mlr3::LearnerClassif,
  public = list(
    #' @description
    #' Creates a new instance of this learner.
    initialize = function() {
      param_set = paradox::ps(
        supp = paradox::p_dbl(
          lower = 0, upper = 1, default = 0.1, tags = "train"),
        conf = paradox::p_dbl(
          lower = 0, upper = 1, default = 0.5, tags = "train"),
        maxlen = paradox::p_int(lower = 2L, default = 5L, tags = "train"),
        pruning = paradox::p_fct(c("M1", "M2"), default = "M1", tags = "train"),
        disc.method = paradox::p_fct(
          c("mdlp", "frequency", "interval", "cluster"),
          default = "mdlp", tags = "train")
      )
      super$initialize(
        id = "classif.cba",
        packages = "arulesCBA",
        feature_types = c("integer", "numeric", "factor", "ordered"),
        predict_types = "response",
        param_set = param_set,
        properties = c("twoclass", "multiclass"),
        label = "Classification Based on Association Rules",
        man = "mlr3arulesCBA::Learner"
      )
    }
  ),
  private = list(
    .train = function(task) {
      param.values = self$param_set$get_values(tags = "train")
      train.df = as.data.frame(task$data())
      cba.args = list(formula = task$formula(), data = train.df)
      do.call(arulesCBA::CBA, c(cba.args, param.values))
    },
    .predict = function(task) {
      test.df = as.data.frame(task$data(cols = task$feature_names))
      pred.class = stats::predict(self$model, newdata = test.df)
      list(response = as.character(pred.class))
    }
  )
)
