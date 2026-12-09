#ifndef ACOUSTICSENSE_HMI_FORMAT_HPP
#define ACOUSTICSENSE_HMI_FORMAT_HPP
#include <touchgfx/Unicode.hpp>
#include <touchgfx/Color.hpp>
#include <cstddef>
#include <cstdio>
namespace acoustic_hmi {
inline touchgfx::colortype rgb(unsigned r, unsigned g, unsigned b) {
    return touchgfx::Color::getColorFromRGB(r,g,b);
}
template<class Widget, std::size_t N>
void text(Widget& widget, touchgfx::Unicode::UnicodeChar (&buffer)[N], const char* value) {
    std::size_t i = 0;
    for (; i + 1 < N && value[i]; ++i) buffer[i] = static_cast<unsigned char>(value[i]);
    buffer[i] = 0;
    widget.setWildcard(buffer);
    widget.invalidate();
}
template<class Widget, std::size_t N, class... Args>
void format(Widget& widget, touchgfx::Unicode::UnicodeChar (&buffer)[N], const char* fmt, Args... args) {
    touchgfx::Unicode::snprintf(buffer, N, fmt, args...);
    widget.setWildcard(buffer);
    widget.invalidate();
}
template<class Widget, std::size_t N>
void milliseconds(Widget& widget, touchgfx::Unicode::UnicodeChar (&buffer)[N], unsigned us) {
    unsigned hundredths = (us + 5u) / 10u;
    format(widget, buffer, "%u.%02u ms", hundredths / 100u, hundredths % 100u);
}
template<class Button>
void selection(Button& button, bool selected, touchgfx::colortype accent) {
    auto border = selected ? accent : rgb(69,64,95);
    auto fg = selected ? accent : rgb(241,243,250);
    button.setBoxWithBorderColors(selected ? rgb(69,64,95) : rgb(41,35,68), rgb(157,131,219), border, border);
    button.setTextColors(fg, fg);
    button.invalidate();
}
}
#endif
