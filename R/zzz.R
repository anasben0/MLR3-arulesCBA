# register the learner in the mlr3 dictionary so that lrn("classif.cba") works
.onLoad <- function(libname, pkgname) {
  mlr3::mlr_learners$add("classif.cba", LearnerClassifCBA)
}
