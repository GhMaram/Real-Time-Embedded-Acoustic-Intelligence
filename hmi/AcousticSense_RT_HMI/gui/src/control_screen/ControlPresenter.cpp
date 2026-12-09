#include <gui/control_screen/ControlView.hpp>
#include <gui/control_screen/ControlPresenter.hpp>

ControlPresenter::ControlPresenter(ControlView& v)
    : view(v)
{

}

void ControlPresenter::activate()
{

}

void ControlPresenter::deactivate()
{

}

void ControlPresenter::refresh()
{
    if (model) view.updateSimulation(model->simulation());
}

void ControlPresenter::simulationChanged(const acoustic::SimulationEngine& engine)
{
    view.updateSimulation(engine);
}

void ControlPresenter::selectPrecision(acoustic::Precision precision)
{
    if (!model) return;
    acoustic::Config c = model->simulation().config();
    if (c.precision == precision) return;
    c.precision = precision;
    model->configure(c);
}

void ControlPresenter::selectLoad(unsigned load)
{
    if (!model) return;
    acoustic::Config c = model->simulation().config();
    if (c.loadPct == load) return;
    c.loadPct = load;
    model->configure(c);
}

void ControlPresenter::changeDeadline(int delta)
{
    if (!model) return;
    acoustic::Config c = model->simulation().config();
    const int next = static_cast<int>(c.deadlineMs) + delta;
    if (next < 10 || next > 1000) return;
    if (c.deadlineMs == static_cast<unsigned>(next)) return;
    c.deadlineMs = static_cast<unsigned>(next);
    model->configure(c);
}

void ControlPresenter::changeSamples(int delta)
{
    if (!model) return;
    acoustic::Config c = model->simulation().config();
    const int next = static_cast<int>(c.samples) + delta;
    if (next < 10 || next > 500) return;
    if (c.samples == static_cast<unsigned>(next)) return;
    c.samples = static_cast<unsigned>(next);
    model->configure(c);
}

void ControlPresenter::start()
{
    if (model) model->start();
}

void ControlPresenter::stop()
{
    if (model) model->stop();
}

void ControlPresenter::reset()
{
    if (model) model->reset();
}
