#ifndef CONTROLVIEW_HPP
#define CONTROLVIEW_HPP

#include <gui_generated/control_screen/ControlViewBase.hpp>
#include <gui/control_screen/ControlPresenter.hpp>

class ControlView : public ControlViewBase
{
public:
    ControlView();
    virtual ~ControlView() {}
    virtual void setupScreen();
    virtual void tearDownScreen();
    void updateSimulation(const acoustic::SimulationEngine& engine);
    void onSelectFP32() override;
    void onSelectINT8() override;
    void onLoad0() override;
    void onLoad25() override;
    void onLoad50() override;
    void onLoad75() override;
    void onDeadlineMinus() override;
    void onDeadlinePlus() override;
    void onSamplesMinus() override;
    void onSamplesPlus() override;
    void onStart() override;
    void onStop() override;
    void onReset() override;
protected:
};

#endif // CONTROLVIEW_HPP
