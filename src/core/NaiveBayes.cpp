#include "NaiveBayes.h"

NaiveBayes::NaiveBayes(/* args */) {}

void NaiveBayes::Train(std::vector<std::string> data,
					   std::vector<std::string> target) {
    
	auto targetMarkIt = target.begin();

	for (const std::string& sentence : data) {

		auto words = StringUtils::splitStringByDelimiters(sentence);

    _classTotalWords[*targetMarkIt] += words.size();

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

std::vector<std::map<std::string, double>> NaiveBayes::PredictProba(
    const std::vector<std::string>& data) {
    
    std::vector<std::map<std::string, double>> results;
    results.reserve(data.size());
    
    for (const std::string& sentence : data) {
        std::map<std::string, double> classProbs;
        auto words = StringUtils::splitStringByDelimiters(sentence);
        for (const auto& [className, features] : _classesFeatures) {
            
            size_t totalAmounts = _classTotalWords[className] + _uniqWords.size();
            
            double logProb = std::log((double)_classesAmount[className] / (double)_lenOfLearnData);
            
            for (const auto& word : words) {
                size_t wordCount = 0;
                auto it = features.find(word);
                if (it != features.end()) {
                    wordCount = it->second;
                }
                logProb += std::log((wordCount + 1.0) / totalAmounts);
            }
            
            classProbs[className] = logProb;
        }
        
        results.push_back(classProbs);
    }
    
    return results;
}
NaiveBayes::~NaiveBayes() {}
