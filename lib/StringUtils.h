#pragma once

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

class StringUtils {

  public:
    static std::vector<std::string>
    splitStringByDelimiters(const std::string &inputString,
                            std::string delimiters = "!?,;.| ") {

        std::vector<std::string> result;
        int startPos = 0;
        int endPos = 0;

        while ((endPos = inputString.find_first_of(delimiters, startPos)) !=
               std::string::npos) {

            if (endPos != startPos) {
                result.push_back(
                    inputString.substr(startPos, endPos - startPos));
            }

            startPos = endPos + 1;
        }

        if (startPos != inputString.length()) {
            result.push_back(inputString.substr(startPos));
        }
        return result;
    }
};
