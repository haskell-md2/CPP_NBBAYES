#include "NaiveBayes.h"

#define TEST_MARK "Not spam"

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

    // std::vector<float> probabilities;

    for (std::string sentence : data) {

        auto words = StringUtils::splitStringByDelimiters(sentence);
        size_t N_c = 0;
        for (const auto &pair : _classesFeatures[TEST_MARK]) {
            N_c += pair.second;
        }
        size_t totalAmounts = N_c + _uniqWords.size();

        std::vector<int> frequency;

        for (auto word : words) {
            std::cout << word << std::endl;
            size_t freq = 1 + _classesFeatures[TEST_MARK][word];
            frequency.push_back(freq);
        }

        std::cout << totalAmounts << std::endl;

        double res = (float)_classesAmount[TEST_MARK] / (float)_lenOfLearnData;
        for (auto f : frequency) {

            std::cout << res << std::endl;
            res *= (float)f / ((float)totalAmounts);
        }

        std::cout << res << std::endl;
    }
}

NaiveBayes::~NaiveBayes() {}
