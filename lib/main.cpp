#include "NaiveBayes.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_bayes_core,module_handle){
    py::class_<NaiveBayes>(module_handle, "NaiveBayes")
        .def(py::init<>())
        .def("train", &NaiveBayes::Train)
        .def("predict", &NaiveBayes::Predict);
}


// int main() {
// 	NaiveBayes nb = NaiveBayes();
// 	nb.Train({"Hi, how are you?", "Congratulations, you won a prize!",
// 			  "Buy the product now and get a discount!",
// 			  "Let's walk this evening"},
// 			 {"Not spam", "Spam", "Spam", "Not spam"});

// 	nb.Predict(
// 		{"Hi, you won a discount and you can get the prize this evening"});
// 	return 0;
// }