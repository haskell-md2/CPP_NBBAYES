#include "NaiveBayes.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_bayes_core, module_handle) {

	py::class_<NaiveBayes>(module_handle, "NaiveBayes")
		.def(py::init<>())
		.def(py::init<std::string>())
		.def("train", &NaiveBayes::Train)
		.def("predict", &NaiveBayes::PredictProba);
}