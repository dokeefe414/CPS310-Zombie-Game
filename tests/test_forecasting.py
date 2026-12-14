"""Run with: python -m unittest discover -s tests -v"""
import unittest
import numpy as np
from forecasting import SlidingWindowAdaptiveKalman, ForecastTracker


class ForecastTests(unittest.TestCase):
    def test_initialization_and_horizon(self):
        model = SlidingWindowAdaptiveKalman(window=5, capacity=1000)
        model.update(200)
        self.assertEqual(model.predict(3), [200., 200., 200.])

    def test_linear_growth_forecast(self):
        model = SlidingWindowAdaptiveKalman(window=10)
        for i in range(80):
            model.update(100 + 4 * i)
        self.assertGreater(model.predict(10)[-1], 100 + 4 * 79)
        self.assertLess(model.predict(10)[-1], 100 + 4 * 89)

    def test_windows_change_forecast_after_shift(self):
        # Old positive trend followed by a recent negative trend.
        series = [100 + 3 * t for t in range(100)]
        series += [series[-1] - 2 * (t + 1) for t in range(12)]
        short = SlidingWindowAdaptiveKalman(window=5)
        long = SlidingWindowAdaptiveKalman(window=100)
        for count in series:
            short.update(count)
            long.update(count)
        self.assertLess(short.predict(10)[-1], long.predict(10)[-1])

    def test_flat_series_stays_near_persistence(self):
        model = SlidingWindowAdaptiveKalman(window=20)
        for _ in range(80):
            model.update(200)
        self.assertAlmostEqual(model.predict(50)[-1], 200, delta=1)

    def test_bounds(self):
        model = SlidingWindowAdaptiveKalman(window=5, capacity=100)
        for value in [90, 95, 100, 100, 100]:
            model.update(value)
        self.assertTrue(all(0 <= p <= 100 for p in model.predict(50)))

    def test_shift_and_rolling_window(self):
        model = SlidingWindowAdaptiveKalman(window=5)
        for value in list(range(100, 140)) + list(range(140, 100, -1)):
            model.update(value)
        self.assertLess(model.state[1], 0)
        self.assertEqual(len(model.innovations), 5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            SlidingWindowAdaptiveKalman(window=2)
        with self.assertRaises(ValueError):
            SlidingWindowAdaptiveKalman().predict()
        with self.assertRaises(ValueError):
            SlidingWindowAdaptiveKalman().update(float("nan"))

    def test_configurable_horizons_do_not_change_filter_state(self):
        model = SlidingWindowAdaptiveKalman(window=20, capacity=1000)
        for value in range(200, 260):
            model.update(value)
        state_before = model.state.copy()
        covariance_before = model.covariance.copy()
        for horizon in (1, 10, 25, 50, 200):
            forecast = model.predict(horizon)
            self.assertEqual(len(forecast), horizon)
            self.assertTrue(all(0 <= value <= 1000 for value in forecast))
        np.testing.assert_array_equal(model.state, state_before)
        np.testing.assert_array_equal(model.covariance, covariance_before)

    def test_live_horizon_selection_and_display_without_tk_window(self):
        from unittest.mock import Mock
        from Zombie_Game import SimulationGUI

        gui = SimulationGUI.__new__(SimulationGUI)
        gui.horizon_var = Mock()
        gui.horizon_var.get.return_value = "25"
        gui.forecast_horizon = 10
        gui.rebuild_forecast = Mock()
        gui.change_horizon()
        self.assertEqual(gui.forecast_horizon, 25)
        gui.rebuild_forecast.assert_called_once_with()

        gui.horizon_var.get.return_value = "not a number"
        gui.change_horizon()
        self.assertEqual(gui.forecast_horizon, 25)
        gui.horizon_var.set.assert_called_with("25")

        gui.forecast_value_label = Mock()
        gui.forecast_detail_label = Mock()
        gui.zombie_history = [200]
        gui.zombie_forecast = [201.0] * 24 + [207.6]
        gui.forecast_tracker = ForecastTracker(horizon=25)
        gui.window_var = Mock()
        gui.window_var.get.return_value = 50
        gui.update_forecast_display()
        gui.forecast_value_label.config.assert_called_once_with(
            text="ZOMBIES IN 25 TICKS: 207.60"
        )
        details = gui.forecast_detail_label.config.call_args.kwargs["text"]
        self.assertIn("Now: 200", details)
        self.assertIn("Predicted change: +7.60", details)

    def test_graph_reserves_future_space_at_any_run_length(self):
        from Zombie_Game import SimulationGUI
        for points in (2, 150, 2000):
            for horizon in (1, 10, 50, 200):
                observed, forecast = SimulationGUI.graph_x_positions(
                    points, horizon, left=35, width=330
                )
                self.assertAlmostEqual(observed(0), 35)
                self.assertAlmostEqual(observed(points - 1), forecast(0))
                self.assertAlmostEqual(forecast(horizon), 365)
                self.assertAlmostEqual(forecast(horizon) - forecast(0), 89.1)
                self.assertLess(observed(points - 1), forecast(horizon))

    def test_no_lookahead_metrics(self):
        tracker = ForecastTracker(horizon=2)
        tracker.record(0, 10, 12, 10)
        tracker.record(1, 11, 13, 11)
        self.assertEqual(tracker.metrics()["n"], 0)
        tracker.record(2, 12, 14, 12)
        self.assertEqual(tracker.metrics()["n"], 1)
        self.assertEqual(tracker.metrics()["mae"], 0)
        self.assertEqual(tracker.metrics()["naive_mae"], 2)


if __name__ == "__main__":
    unittest.main()
