#include "NaiveBayes.h"

NaiveBayes::NaiveBayes(/* args */) {}

void NaiveBayes::Train(std::vector<std::string> data,
					   std::vector<std::string> target) {

	auto targetMarkIt = target.begin();

	for (std::string sentence : data) {

		auto words = StringUtils::splitStringByDelimiters(sentence);
		for (auto word : words) {

			if (_uniqWords.find(word) == _uniqWords.end()) {

				_uniqWords.insert(word);
			}

			_classesFeatures[*targetMarkIt][word]++;
		}

		_classesAmount[*targetMarkIt]++;

		_lenOfLearnData++;
		targetMarkIt = std::next(targetMarkIt);
	}
}

void NaiveBayes::Predict(std::vector<std::string> data) {

	for (std::string sentence : data) {
		for (auto &clsF : _classesFeatures) {
			auto words = StringUtils::splitStringByDelimiters(sentence);
			size_t N_c = 0;
			for (const auto &pair : _classesFeatures[clsF.first]) {
				N_c += pair.second;
			}
			size_t totalAmounts = N_c + _uniqWords.size();

			std::vector<int> frequency;

			for (auto word : words) {
				size_t freq = 1 + _classesFeatures[clsF.first][word];
				frequency.push_back(freq);
			}

      double logRes = std::log((double)_classesAmount[clsF.first] / (double)_lenOfLearnData);
      for (auto f : frequency) {
          logRes += std::log((double)f / (double)totalAmounts);
      }

      std::cout << logRes << " " << clsF.first << std::endl;
		}
	}
}

NaiveBayes::~NaiveBayes() {}
