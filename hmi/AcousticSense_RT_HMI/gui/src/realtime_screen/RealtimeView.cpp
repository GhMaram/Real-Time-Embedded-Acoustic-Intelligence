#include <gui/realtime_screen/RealtimeView.hpp>
#include <gui/model/HmiFormat.hpp>
#include <touchgfx/Color.hpp>

using namespace acoustic_hmi;

RealtimeView::RealtimeView()
{

}

void RealtimeView::setupScreen()
{
    RealtimeViewBase::setupScreen();
    inferenceGraph.clear();
    cpuGraph.clear();
    inferenceGraphLine1Painter.setColor(rgb(255,180,84));
    cpuGraphLine1Painter.setColor(rgb(229,232,107));
    presenter->refresh();
}

void RealtimeView::tearDownScreen()
{
    RealtimeViewBase::tearDownScreen();
}

void RealtimeView::updateSimulation(const acoustic::SimulationEngine& e)
{
    const acoustic::Sample& s = e.latest();
    if (e.hasSample()) {
        milliseconds(inferenceValue, inferenceValueBuffer, s.inferUs);
        milliseconds(responseValue, responseValueBuffer, s.responseUs);
        format(cpuValue, cpuValueBuffer, "%u%c", s.cpuPct, '%');
    } else {
        text(inferenceValue, inferenceValueBuffer, "--");
        text(responseValue, responseValueBuffer, "--");
        text(cpuValue, cpuValueBuffer, "--");
    }
    format(missesValue, missesValueBuffer, "%u", e.missed());
    missesValue.setColor(e.missed() ? rgb(239,129,141) : rgb(69,214,163));
    missesValue.invalidate();
    format(deadlineInfo, deadlineInfoBuffer, "Deadline: %u ms", e.config().deadlineMs);
    text(deadlineStatus, deadlineStatusBuffer, !e.hasSample() ? "NO DATA" : e.missed() ? "MISSES" : "NO MISSES");
    deadlineStatus.setColor(!e.hasSample() ? rgb(224,181,104) : e.missed() ? rgb(239,129,141) : rgb(69,214,163));
    deadlineStatus.invalidate();
    inferenceGraph.clear();
    cpuGraph.clear();
    acoustic::Sample point;
    for (std::size_t i = 0; e.historyAt(i, point); ++i) {
        inferenceGraph.addDataPoint(point.inferUs / 1000.0f);
        cpuGraph.addDataPoint(static_cast<float>(point.cpuPct));
    }
    inferenceGraph.invalidate();
    cpuGraph.invalidate();
}
