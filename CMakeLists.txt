cmake_minimum_required(VERSION 3.4...3.18)
project(bayescore)

find_package(pybind11 REQUIRED)

pybind11_add_module(_bayes_core src/core/main.cpp src/core/NaiveBayes.cpp)
