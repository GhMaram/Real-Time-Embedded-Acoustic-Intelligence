#ifndef REALTIMEVIEW_HPP
#define REALTIMEVIEW_HPP

#include <gui_generated/realtime_screen/RealtimeViewBase.hpp>
#include <gui/realtime_screen/RealtimePresenter.hpp>

class RealtimeView : public RealtimeViewBase
{
public:
    RealtimeView();
    virtual ~RealtimeView() {}
    virtual void setupScreen();
    virtual void tearDownScreen();
    void updateSimulation(const acoustic::SimulationEngine& engine);
protected:
};

#endif // REALTIMEVIEW_HPP
