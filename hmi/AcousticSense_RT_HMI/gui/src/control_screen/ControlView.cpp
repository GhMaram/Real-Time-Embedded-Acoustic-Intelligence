#include <gui/control_screen/ControlView.hpp>
#include <gui/model/HmiFormat.hpp>
#include <touchgfx/Color.hpp>

using namespace acoustic_hmi;

ControlView::ControlView()
{

}

void ControlView::setupScreen()
{
    ControlViewBase::setupScreen();
    statusDot.setCenter(9, 9);
    statusDot.setRadius(8);
    presenter->refresh();
}

void ControlView::tearDownScreen()
{
    ControlViewBase::tearDownScreen();
}

void ControlView::updateSimulation(const acoustic::SimulationEngine& e)
{
    const acoustic::Config& c = e.config();
    const bool running = e.state() == acoustic::State::Running;
    const bool int8 = c.precision == acoustic::Precision::INT8;
    selection(btnFP32, !int8, rgb(232,180,217));
    selection(btnINT8, int8, rgb(87,199,212));
    selection(btnLoad0, c.loadPct == 0, rgb(229,232,107));
    selection(btnLoad25, c.loadPct == 25, rgb(229,232,107));
    selection(btnLoad50, c.loadPct == 50, rgb(229,232,107));
    selection(btnLoad75, c.loadPct == 75, rgb(229,232,107));
    format(workloadValue, workloadValueBuffer, "%u%c", c.loadPct, '%');
    format(deadlineValue, deadlineValueBuffer, "%u", c.deadlineMs);
    format(samplesValue, samplesValueBuffer, "%u", c.samples);
    const char* state = "READY";
    auto color = rgb(224,181,104);
    switch(e.state()) {
        case acoustic::State::Running: state = "RUNNING"; color = rgb(112,183,242); break;
        case acoustic::State::Completed: state = "COMPLETED"; color = rgb(69,214,163); break;
        case acoustic::State::Stopped: state = "STOPPED"; color = rgb(239,129,141); break;
        default: break;
    }
    text(experimentState, experimentStateBuffer, state);
    experimentState.setColor(color);
    experimentState.invalidate();
    statusDotPainter.setColor(color);
    statusDot.invalidate();
    format(processedValue, processedValueBuffer, "%u / %u", e.processed(), c.samples);
    format(progressPercentage, progressPercentageBuffer, "%u%c completed", e.progressPct(), '%');
    progressBarBg.invalidate();
    const unsigned width = 272u * e.processed() / c.samples;
    progressBarFill.setWidth(static_cast<int16_t>(width ? width : 1u));
    progressBarFill.setVisible(e.processed() != 0);
    progressBarFill.invalidate();
    btnFP32.setTouchable(!running);
    btnINT8.setTouchable(!running);
    btnLoad0.setTouchable(!running);
    btnLoad25.setTouchable(!running);
    btnLoad50.setTouchable(!running);
    btnLoad75.setTouchable(!running);
    btnDeadlineMinus.setTouchable(!running);
    btnDeadlinePlus.setTouchable(!running);
    btnSamplesMinus.setTouchable(!running);
    btnSamplesPlus.setTouchable(!running);
    btnStart.setTouchable(!running);
    btnStop.setTouchable(running);
}

void ControlView::onSelectFP32() { presenter->selectPrecision(acoustic::Precision::FP32); }

void ControlView::onSelectINT8() { presenter->selectPrecision(acoustic::Precision::INT8); }

void ControlView::onLoad0() { presenter->selectLoad(0); }

void ControlView::onLoad25() { presenter->selectLoad(25); }

void ControlView::onLoad50() { presenter->selectLoad(50); }

void ControlView::onLoad75() { presenter->selectLoad(75); }

void ControlView::onDeadlineMinus() { presenter->changeDeadline(-10); }

void ControlView::onDeadlinePlus() { presenter->changeDeadline(10); }

void ControlView::onSamplesMinus() { presenter->changeSamples(-10); }

void ControlView::onSamplesPlus() { presenter->changeSamples(10); }

void ControlView::onStart() { presenter->start(); }

void ControlView::onStop() { presenter->stop(); }

void ControlView::onReset() { presenter->reset(); }
