#pragma once

#include <dlfcn.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../text_utils.h"

namespace m5tts {
class TextNormalizer {
 public:
  TextNormalizer(const std::string& library, const std::filesystem::path& models)
      : library_(dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL), dlclose) {
    if (!library_) throw std::runtime_error("WeTextProcessing: " + std::string(dlerror()));
    const auto create = Symbol<void* (*)(const char*, const char*)>("wetext_create_processor");
    const auto destroy = Symbol<void (*)(void*)>("wetext_destroy_processor");
    normalize_ = Symbol<decltype(normalize_)>("wetext_normalize");
    free_string_ = Symbol<decltype(free_string_)>("wetext_free_string");
    chinese_ = Load(models, "zh", create, destroy);
    english_ = Load(models, "en", create, destroy);
  }

  std::string Normalize(const std::string& text, bool chinese) const {
    const auto* result = normalize_((chinese ? chinese_ : english_).get(), text.c_str());
    const std::unique_ptr<const char, decltype(free_string_)> speech(result, free_string_);
    return speech && *speech ? std::string(speech.get()) : text;
  }

 private:
  using Processor = std::unique_ptr<void, void (*)(void*)>;

  template <typename Function>
  Function Symbol(const char* name) const {
    const auto symbol = dlsym(library_.get(), name);
    if (!symbol) throw std::runtime_error("WeTextProcessing: missing symbol " + std::string(name));
    return reinterpret_cast<Function>(symbol);
  }

  static Processor Load(const std::filesystem::path& models, const std::string& language,
                        void* (*create)(const char*, const char*), void (*destroy)(void*)) {
    const auto tagger = models / (language + "_tn_tagger.fst");
    const auto verbalizer = models / (language + "_tn_verbalizer.fst");
    for (const auto& file : {tagger, verbalizer}) {
      if (!std::filesystem::is_regular_file(file) || std::filesystem::file_size(file) == 0)
        throw std::runtime_error("WeTextProcessing: missing or empty model " + file.string());
    }
    Processor processor(create(tagger.c_str(), verbalizer.c_str()), destroy);
    if (!processor)
      throw std::runtime_error("WeTextProcessing: failed to load " + language + " models");
    return processor;
  }

  std::unique_ptr<void, int (*)(void*)> library_;
  Processor chinese_{nullptr, nullptr};
  Processor english_{nullptr, nullptr};
  const char* (*normalize_)(void*, const char*) = nullptr;
  void (*free_string_)(const char*) = nullptr;
};

class StreamingTextNormalization {
 public:
  StreamingTextNormalization(const TextNormalizer& normalizer, std::string_view language)
      : normalizer_(normalizer), force_chinese_(language == "[zh]"),
        automatic_(language.empty()) {}

  std::string Feed(std::string_view delta, bool final) {
    pending_.append(delta);
    const std::string_view input(pending_);
    std::string spoken;
    std::size_t offset = 0;
    while (offset < input.size()) {
      const auto remainder = input.substr(offset);
      constexpr std::string_view open = "<think>", close = "</think>";
      if (StartsWith(remainder, open) || StartsWith(remainder, close)) {
        thinking_ = StartsWith(remainder, open);
        offset += thinking_ ? open.size() : close.size();
        continue;
      }
      if (StartsWith(open, remainder) || StartsWith(close, remainder)) {
        if (!final) break;
        offset = input.size();
        continue;
      }
      const auto width = Utf8Width(input[offset]);
      if (width > remainder.size()) {
        if (final) offset = input.size();
        break;
      }
      if (thinking_) {
        offset += width;
        continue;
      }
      const uint32_t cp = Codepoint(offset);
      if (Alnum(input[offset]) || Contains(".+-", input[offset]) ||
          Currency(cp) || FullwidthNumeric(cp)) {
        const auto end = ExpressionEnd(input, offset, final);
        if (end == std::string_view::npos) break;
        if (end > offset) {
          const auto expression = input.substr(offset, end - offset);
          if (automatic_ && !seen_chinese_) {
            seen_chinese_ = (end < input.size() && text_utils::IsChinese(Codepoint(end))) ||
                ContainsChinese(offset, end);
          }
          spoken += Verbalize(expression, force_chinese_ || (automatic_ && seen_chinese_));
          offset = end;
          continue;
        }
      }
      spoken.append(input.substr(offset, width));
      if (text_utils::IsChinese(cp)) seen_chinese_ = true;
      if (cp == U'。' || cp == U'！' || cp == U'？' || Contains(".!?", input[offset]))
        seen_chinese_ = false;
      offset += width;
    }
    pending_.erase(0, offset);
    return spoken;
  }

 private:
  static bool StartsWith(std::string_view value, std::string_view prefix) {
    return value.substr(0, prefix.size()) == prefix;
  }

  static bool Contains(std::string_view list, char character) {
    return list.find(character) != std::string_view::npos;
  }

  static bool Digit(char character) { return character >= '0' && character <= '9'; }
  static bool Alpha(char character) {
    return (character >= 'a' && character <= 'z') ||
           (character >= 'A' && character <= 'Z');
  }
  static bool Alnum(char character) { return Alpha(character) || Digit(character); }

  static bool Currency(uint32_t cp) {
    return cp == U'$' || cp == U'￥' || cp == U'¥' || cp == U'£' || cp == U'€';
  }

  static bool FullwidthNumeric(uint32_t cp) {
    return (cp >= U'０' && cp <= U'９') || cp == U'％' ||
        cp == U'．' || cp == U'＋' || cp == U'－';
  }

  static std::size_t Utf8Width(unsigned char byte) {
    if (byte >= 0xC2 && byte <= 0xDF) return 2;
    if (byte >= 0xE0 && byte <= 0xEF) return 3;
    if (byte >= 0xF0 && byte <= 0xF4) return 4;
    return 1;
  }

  uint32_t Codepoint(std::size_t offset) const { return text_utils::Next(pending_, &offset); }

  bool ContainsChinese(std::size_t begin, std::size_t end) const {
    while (begin < end) {
      if (text_utils::IsChinese(text_utils::Next(pending_, &begin))) return true;
    }
    return false;
  }

  static bool Scheme(std::string_view prefix) {
    return prefix == "https" || prefix == "http" ||
           prefix == "HTTPS" || prefix == "HTTP";
  }

  static bool Electronic(std::string_view value) {
    const auto scheme_end = value.find("://");
    if (scheme_end != std::string_view::npos && Scheme(value.substr(0, scheme_end)))
      return scheme_end + 3 < value.size();
    const auto authority = value.substr(0, value.find_first_of("/:?#"));
    const auto suffix_begin = authority.rfind('.');
    if (suffix_begin == std::string_view::npos || suffix_begin == 0) return false;
    const auto suffix = authority.substr(suffix_begin + 1);
    if (suffix.size() >= 2 && std::all_of(suffix.begin(), suffix.end(), Alpha))
      return true;
    // IPv4 addresses have four numeric components.
    return std::count(authority.begin(), authority.end(), '.') == 3 &&
        std::all_of(authority.begin(), authority.end(),
                    [](char c) { return Digit(c) || c == '.'; });
  }

  // Returns npos while a boundary still depends on the next Qwen token.
  std::size_t ExpressionEnd(std::string_view input, std::size_t begin, bool final) const {
    bool numeric = false;
    for (std::size_t i = begin; i < input.size();) {
      const char c = input[i];
      const auto width = Utf8Width(c);
      if (width > input.size() - i) return final ? i : std::string_view::npos;
      const uint32_t cp = width == 1 ? static_cast<unsigned char>(c) : Codepoint(i);
      const auto prefix = input.substr(begin, i - begin);
      const bool number_at_start = numeric && !Alpha(input[begin]);
      if (Alnum(c) || FullwidthNumeric(cp) ||
          (i == begin && (Contains("+-", c) || Currency(cp)))) {
        numeric = numeric || Digit(c) || (cp >= U'０' && cp <= U'９');
        i += width;
        continue;
      }
      if (number_at_start && c == '%') {
        ++i;
        continue;
      }
      if (c == ',' && number_at_start) {
        std::size_t next = i + 1;
        while (next < input.size() && next - i <= 4 && Digit(input[next])) ++next;
        if (next == input.size() && !final && next - i <= 4) return std::string_view::npos;
        if (next - i != 4) return i;
        ++i;
        continue;
      }
      if (Contains(".:/-?@_+", c)) {
        const bool time = c == ':' && number_at_start;
        const bool url_punctuation = Contains(":/?+-", c) && Electronic(prefix);
        const bool join = c == '.' || c == '-' || c == '_' || c == '@' ||
            (c == '+' && i > begin) || time || (c == ':' && Scheme(prefix)) ||
            (c == '/' && (number_at_start || prefix.find(":/") != std::string_view::npos ||
                          (!prefix.empty() && prefix.back() == ':' &&
                           Scheme(prefix.substr(0, prefix.size() - 1))))) ||
            url_punctuation;
        if (!join) return i;
        if (i + 1 == input.size()) {
          if (!final) return std::string_view::npos;
          return url_punctuation && c == '/' ? i + 1 : i;
        }
        if (Alnum(input[i + 1]) || (c == '/' && input[i + 1] == '/') ||
            (c == ':' && input[i + 1] == '/') ||
            (url_punctuation && Contains("%~?&=+#./_-", input[i + 1]))) {
          if (!time || Digit(input[i + 1]) || url_punctuation) {
            ++i;
            continue;
          }
        }
        return url_punctuation && c == '/' ? i + 1 : i;
      }
      if (Contains("&=#%~", c) && Electronic(prefix)) {
        ++i;
        continue;
      }
      static constexpr std::u32string_view units = U"年月日号时分秒元角块钱点度至到万亿克米升";
      if (number_at_start && units.find(cp) != std::u32string_view::npos) {
        i += width;
        continue;
      }
      const bool after_currency = i == begin + Utf8Width(input[begin]) &&
          Currency(Codepoint(begin));
      if ((number_at_start || after_currency) && (c == ' ' || c == '\t')) {
        const auto next = input.find_first_not_of(" \t", i);
        if (next == std::string_view::npos) return final ? i : next;
        if (Utf8Width(input[next]) > input.size() - next)
          return final ? i : std::string_view::npos;
        const auto next_cp = Codepoint(next);
        const bool after_number = number_at_start &&
            (units.find(next_cp) != std::u32string_view::npos || next_cp == U'%' || next_cp == U'％');
        const bool before_amount = after_currency &&
            (Digit(input[next]) || next_cp == U'.' || FullwidthNumeric(next_cp));
        if (after_number || before_amount) {
          i = next;
          continue;
        }
      }
      return i;
    }
    return final ? input.size() : std::string_view::npos;
  }

  static std::string Spell(std::string_view expression, bool chinese, bool address) {
    static constexpr const char* chinese_digits[] = {"零","一","二","三","四","五","六","七","八","九"};
    static constexpr const char* english_digits[] = {
        "zero","one","two","three","four","five","six","seven","eight","nine"};
    static constexpr char symbols[] = ".:/?@&=-_#%+~";
    static constexpr const char* chinese_symbols[] = {
        "点","冒号","斜杠","问号","艾特","和","等号","短横线","下划线","井号","百分号","加号","波浪号"};
    static constexpr const char* english_symbols[] = {
        "dot","colon","slash","question mark","at","ampersand","equals","hyphen",
        "underscore","hash","percent","plus","tilde"};
    std::string out;
    auto append = [&](std::string_view word) {
      if (!out.empty() && (!chinese || (static_cast<unsigned char>(out.back()) < 0x80 &&
                                      static_cast<unsigned char>(word.front()) < 0x80)))
        out += ' ';
      out.append(word);
    };
    for (std::size_t i = 0; i < expression.size();) {
      const char c = expression[i];
      const auto symbol = std::string_view(symbols).find(c);
      if (Digit(c)) {
        append((chinese ? chinese_digits : english_digits)[c - '0']);
      } else if (symbol != std::string_view::npos) {
        if (!address && c == '.') append(chinese ? "点" : "point");
        else append((chinese ? chinese_symbols : english_symbols)[symbol]);
      } else {
        const auto start = i++;
        while (i < expression.size() && Alpha(expression[i])) ++i;
        const auto word = expression.substr(start, i - start);
        if (address && (Scheme(word) || word == "www" || word == "WWW")) {
          for (std::size_t j = 0; j < word.size(); ++j) {
            append(word.substr(j, 1));
          }
        } else {
          append(word);
        }
        continue;
      }
      ++i;
    }
    return out;
  }

  std::string Verbalize(std::string_view expression, bool chinese) const {
    if (Electronic(expression)) return Spell(expression, chinese, true);
    const std::string input(expression);
    std::string normalized_width;
    for (std::size_t i = 0; i < input.size();) {
      const auto start = i;
      const auto cp = text_utils::Next(input, &i);
      if (FullwidthNumeric(cp)) normalized_width += static_cast<char>(cp - 0xFEE0);
      else normalized_width.append(input, start, i - start);
    }
    std::size_t first = 0;
    const auto first_cp = text_utils::Next(normalized_width, &first);
    if (Currency(first_cp)) {
      const auto amount = normalized_width.find_first_not_of(" \t", first);
      if (amount != std::string::npos) normalized_width.erase(first, amount - first);
    }
    if (normalized_width.size() > 1 && normalized_width.back() == '%') {
      const auto number_end = normalized_width.find_last_not_of(" \t", normalized_width.size() - 2);
      if (number_end != std::string::npos)
        normalized_width.erase(number_end + 1, normalized_width.size() - number_end - 2);
    }
    const std::string_view text(normalized_width);
    if (std::none_of(text.begin(), text.end(), Digit)) return normalized_width;
    const bool all_digits = std::all_of(text.begin(), text.end(), Digit);
    const bool version = text.size() > 2 && (text[0] == 'v' || text[0] == 'V') &&
        Digit(text[1]) && text.find('.') != std::string_view::npos &&
        std::all_of(text.begin() + 1, text.end(), [](char c) { return Digit(c) || c == '.'; });
    if ((all_digits && text.size() > 1 && text[0] == '0') || version)
      return Spell(text, chinese, false);
    const auto point = text.find('.');
    if (chinese && point != std::string_view::npos) {
      auto whole = text.substr(0, point);
      const auto magnitude = !whole.empty() && Contains("+-", whole[0]) ? whole.substr(1) : whole;
      const auto fraction = text.substr(point + 1);
      if (!fraction.empty() && std::all_of(fraction.begin(), fraction.end(), Digit) &&
          std::all_of(magnitude.begin(), magnitude.end(), [](char c) { return Digit(c) || c == ','; })) {
        // The Chinese date graph can interpret a bare decimal such as 12.5 as month/day.
        std::string number(whole);
        if (magnitude.empty()) number += '0';
        return normalizer_.Normalize(number, true) + "点" + Spell(fraction, true, false);
      }
    }
    return normalizer_.Normalize(normalized_width, chinese);
  }

  const TextNormalizer& normalizer_;
  const bool force_chinese_, automatic_;
  std::string pending_;
  bool seen_chinese_ = false, thinking_ = false;
};
}  // namespace m5tts
