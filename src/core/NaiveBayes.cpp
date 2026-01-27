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

    for (const auto& [className, count] : _classesAmount) {
        _classPriors[className] = std::log((double)count / (double)_lenOfLearnData);
    }


    for (const auto& [className, features] : _classesFeatures) {
        size_t totalAmounts = _classTotalWords[className] + _uniqWords.size();
        double logSmoothing = std::log(1.0 / totalAmounts);
        _logSmoothing[className] = logSmoothing;
        
        for (const auto& [word, count] : features) {
            _logWordProbs[className][word] = std::log((count + 1.0) / totalAmounts);
        }
    }

}

std::vector<std::unordered_map<std::string, double>> NaiveBayes::PredictProba(
    const std::vector<std::string>& data) {
    
    std::vector<std::unordered_map<std::string, double>> results;
    results.reserve(data.size());
    
    for (const std::string& sentence : data) {
        std::unordered_map<std::string, double> classProbs;
        auto words = StringUtils::splitStringByDelimiters(sentence);
        for (const auto& [className, features] : _classesFeatures) {
            
            size_t totalAmounts = _classTotalWords[className] + _uniqWords.size();
            
            double logProb = _classPriors[className];
            
            for (const auto& word : words) {
                auto it = _logWordProbs[className].find(word);
                if (it != _logWordProbs[className].end()) {
                    logProb += it->second;
                } else {
                    logProb += _logSmoothing[className];
                }
            }
            
            classProbs[className] = logProb;
        }
        
        results.emplace_back(classProbs);
    }
    
    return results;
}
NaiveBayes::~NaiveBayes() {}
