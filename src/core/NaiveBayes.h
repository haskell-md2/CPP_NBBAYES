#pragma once

#include "StringUtils.h"

#include <map>
#include <ranges>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <math.h>

#include <iostream>

class NaiveBayes {
  private:
	std::unordered_map<std::string, std::unordered_map<std::string, size_t>>
		_classesFeatures;
	std::unordered_set<std::string> _uniqWords;
	std::unordered_map<std::string, size_t> _classesAmount;
	std::unordered_map<std::string, size_t> _classTotalWords;
	int _lenOfLearnData = 0;

	const std::string _delimiters;

	void ClearData();

  public:
	NaiveBayes() : _delimiters("!?,;.| ") {}
	NaiveBayes(const std::string &delimiters) : _delimiters(delimiters){};
	~NaiveBayes(){};

	void Train(std::vector<std::string> data, std::vector<std::string> target);

	std::vector<std::map<std::string, double>>
	PredictProba(const std::vector<std::string> &data);
};
