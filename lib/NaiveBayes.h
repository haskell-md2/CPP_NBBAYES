#pragma once

#include "StringUtils.h"

#include <ranges>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <iostream>

class NaiveBayes {
  private:
    std::unordered_map<std::string, std::unordered_map<std::string, size_t>>
        _classesFeatures;
    std::unordered_set<std::string> _uniqWords;
    std::unordered_map<std::string, size_t> _classesAmount;

    int _lenOfLearnData = 0;

  public:
    NaiveBayes(/* args */);
    ~NaiveBayes();

    void Train(std::vector<std::string> data, std::vector<std::string> target);

    void Predict(std::vector<std::string> data);
};
