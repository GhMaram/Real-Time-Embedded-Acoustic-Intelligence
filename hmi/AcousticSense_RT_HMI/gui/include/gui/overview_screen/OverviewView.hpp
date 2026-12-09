#ifndef OVERVIEWVIEW_HPP
#define OVERVIEWVIEW_HPP

#include <gui_generated/overview_screen/OverviewViewBase.hpp>
#include <gui/overview_screen/OverviewPresenter.hpp>

class OverviewView : public OverviewViewBase
{
public:
    OverviewView();
    virtual ~OverviewView() {}
    virtual void setupScreen();
    virtual void tearDownScreen();
    void updateSimulation(const acoustic::SimulationEngine& engine);
protected:
};

#endif // OVERVIEWVIEW_HPP
