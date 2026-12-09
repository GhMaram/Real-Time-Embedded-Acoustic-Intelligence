#include <gui/overview_screen/OverviewView.hpp>
#include <gui/model/HmiFormat.hpp>
#include <touchgfx/Color.hpp>

using namespace acoustic_hmi;

OverviewView::OverviewView()
{

}

void OverviewView::setupScreen()
{
    OverviewViewBase::setupScreen();
    anomalyGraph.clear();
    presenter->refresh();
}

void OverviewView::tearDownScreen()
{
    OverviewViewBase::tearDownScreen();
}

void OverviewView::updateSimulation(const acoustic::SimulationEngine& e)
{
    const acoustic::Sample& s = e.latest();
    const bool have = e.hasSample();
    text(statusValue, statusValueBuffer, have ? (s.anomaly ? "ANOMALY" : "NORMAL") : "WAITING");
    statusValue.setColor(have ? (s.anomaly ? rgb(239,129,141) : rgb(128,189,169)) : rgb(224,181,104));
    statusValue.invalidate();
    if (have) {
        const unsigned score = static_cast<unsigned>(s.score * 1000.0f + 0.5f);
        format(scoreValue, scoreValueBuffer, "%u.%03u", score / 1000u, score % 1000u);
        milliseconds(latencyValue, latencyValueBuffer, s.inferUs);
        format(cpuValue, cpuValueBuffer, "%u%c", s.cpuPct, '%');
    } else {
        text(scoreValue, scoreValueBuffer, "--");
        text(latencyValue, latencyValueBuffer, "--");
        text(cpuValue, cpuValueBuffer, "--");
    }
    text(modelValue, modelValueBuffer, e.config().precision == acoustic::Precision::INT8 ? "INT8" : "FP32");
    format(deadlineValue, deadlineValueBuffer, "%u", e.missed());
    deadlineValue.setColor(e.missed() ? rgb(239,129,141) : rgb(69,214,163));
    deadlineValue.invalidate();
    anomalyGraph.clear();
    acoustic::Sample point;
    for (std::size_t i = 0; e.historyAt(i, point); ++i)
        anomalyGraph.addDataPoint(point.score * 100.0f);
    anomalyGraph.invalidate();
}
