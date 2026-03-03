use plotters::prelude::*;
use std::{fs, path::Path, time::Instant};
use csv::Writer;
use std::error::Error;

#[derive(Debug, Clone, serde::Serialize)]
struct Point {
    x: f64,
    y: f64,
}

#[derive(Debug, Clone, serde::Serialize)]
struct ExperimentResult {
    dataset: String,
    file_name: String,
    method: String,
    alpha: f64,
    gamma: Option<f64>,
    epochs: usize,
    a: f64,
    b: f64,
    iterations: usize,
    duration_ms: u128,
}

#[derive(Debug, Clone)]
struct ExperimentConfig {
    dataset_dir: &'static str,
    size_name: &'static str,
    alpha: f64,
    epochs: usize,
    max_alpha_gd: f64, // renamed for clarity
}

fn main() -> Result<(), Box<dyn Error>> {
    let configs = vec![
        ExperimentConfig {
            dataset_dir: "data",
            size_name: "small",
            alpha: 0.01,
            epochs: 1000,
            max_alpha_gd: 0.001,
        },
        ExperimentConfig {
            dataset_dir: "bigdata",
            size_name: "big",
            alpha: 0.1,
            epochs: 5000,
            max_alpha_gd: 0.001,
        },
    ];

    let mut wtr = Writer::from_path("experiment_results.csv")?;

    // Write header
    wtr.write_record(&[
        "dataset", "file_name", "method", "alpha", "gamma", "epochs", "a", "b", 
        "iterations", "duration_ms"
    ])?;

    for config in configs {
        let data_folder = fs::read_dir(config.dataset_dir)?;
        for entry in data_folder {
            let file = entry?;
            let file_path = file.path();
            let coords = csv_to_vec(&file_path);  // Removed unnecessary ?

            let file_name = file_path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown").to_string();

            let (a_analytical, b_analytical) = analytical_regression(&coords);

            // Analytical
            let analytical_result = ExperimentResult {
                dataset: config.size_name.to_string(),
                file_name: file_name.clone(),
                method: "analytical".to_string(),
                alpha: 0.0,
                gamma: None,
                epochs: 0,
                a: a_analytical,
                b: b_analytical,
                iterations: 0,
                duration_ms: 0,
            };
            wtr.serialize(&analytical_result)?;

            // GD only if alpha is small enough
            if config.alpha <= config.max_alpha_gd {
                let (gd_a, gd_b, gd_iters, gd_ms) = gradient_descent(&coords, config.alpha, config.epochs);
                let gd_exp = ExperimentResult {
                    dataset: config.size_name.to_string(),
                    file_name: file_name.clone(),
                    method: "gd".to_string(),
                    alpha: config.alpha,
                    gamma: None,
                    epochs: config.epochs,
                    a: gd_a,
                    b: gd_b,
                    iterations: gd_iters,
                    duration_ms: gd_ms,
                };
                wtr.serialize(&gd_exp)?;
            }

            // RMSProp with different gammas
            let gammas = vec![0.001, 0.01, 0.1];
            for &gamma in &gammas {
                let (rms_a, rms_b, rms_iters, rms_ms) = rmsprop(&coords, config.alpha, config.epochs, gamma);
                let rms_exp = ExperimentResult {
                    dataset: config.size_name.to_string(),
                    file_name: file_name.clone(),
                    method: "rmsprop".to_string(),
                    alpha: config.alpha,
                    gamma: Some(gamma),
                    epochs: config.epochs,
                    a: rms_a,
                    b: rms_b,
                    iterations: rms_iters,
                    duration_ms: rms_ms,
                };
                wtr.serialize(&rms_exp)?;
            }

            // Plot with analytical, GD (if computed), RMSProp best (γ=0.1)
            let (rms_a_best, rms_b_best, _, _) = rmsprop(&coords, config.alpha, config.epochs, 0.1);
            let (gd_a_plot, gd_b_plot) = if config.alpha <= config.max_alpha_gd {
                let res = gradient_descent(&coords, config.alpha, config.epochs);
                (res.0, res.1)
            } else {
                (0.0, 0.0)  // Placeholder for plot
            };

            let plot_dir = if config.size_name == "small" { "plots" } else { "bigplots" };
            fs::create_dir_all(plot_dir)?;
            let plot_name = format!("plot_{}_{}.png", config.size_name, file_name);
            create_three_method_plot(&plot_name, plot_dir, &coords, 
                                   a_analytical, b_analytical, 
                                   gd_a_plot, gd_b_plot,
                                   rms_a_best, rms_b_best)?;
        }
    }

    println!("All experiments completed. Results saved to experiment_results.csv");
    Ok(())
}

fn rmsprop(coords: &[Point], alpha: f64, epochs: usize, gamma: f64) -> (f64, f64, usize, u128) {
    let start = Instant::now();
    let n = coords.len() as f64;
    let mut a = 0.0;
    let mut b = 0.0;
    let mut iterations = 0;
    let mut accum_a = 0.0;
    let mut accum_b = 0.0;
    let eps = 1e-8;

    for _ in 0..epochs {
        let mut grad_a = 0.0;
        let mut grad_b = 0.0;

        for point in coords {
            let err = (a * point.x + b) - point.y;
            grad_a += 2.0 * err * point.x;
            grad_b += 2.0 * err;
        }

        grad_a /= n;
        grad_b /= n;

        accum_a = gamma * accum_a + (1.0 - gamma) * grad_a * grad_a;
        accum_b = gamma * accum_b + (1.0 - gamma) * grad_b * grad_b;

        a -= (alpha / (accum_a.sqrt() + eps)) * grad_a;
        b -= (alpha / (accum_b.sqrt() + eps)) * grad_b;

        iterations += 1;

        if grad_a.abs() < 1e-6 && grad_b.abs() < 1e-6 { break; }
    }

    let duration = start.elapsed().as_millis();
    (a, b, iterations, duration)
}

fn gradient_descent(coords: &[Point], alpha: f64, epochs: usize) -> (f64, f64, usize, u128) {
    let start = Instant::now();
    let n = coords.len() as f64;
    let mut a = 0.0;
    let mut b = 0.0;
    let mut iterations = 0;

    for _ in 0..epochs {
        let mut grad_a = 0.0;
        let mut grad_b = 0.0;

        for point in coords {
            let err = (a * point.x + b) - point.y;
            grad_a += 2.0 * err * point.x;
            grad_b += 2.0 * err;
        }

        grad_a /= n;
        grad_b /= n;

        a -= alpha * grad_a;
        b -= alpha * grad_b;

        iterations += 1;

        if grad_a.abs() < 1e-6 && grad_b.abs() < 1e-6 { break; }
    }

    let duration = start.elapsed().as_millis();
    (a, b, iterations, duration)
}

fn analytical_regression(coords: &[Point]) -> (f64, f64) {
    let n = coords.len() as f64;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_xy = 0.0;
    let mut sum_x_sqr = 0.0;
    for point in coords {
        sum_x += point.x;
        sum_y += point.y;
        sum_xy += point.x * point.y;
        sum_x_sqr += point.x * point.x;
    }

    let denom = n * sum_x_sqr - sum_x * sum_x;
    let a = if denom.abs() > 1e-10 { (n * sum_xy - sum_x * sum_y) / denom } else { 0.0 };
    let b = (sum_y - a * sum_x) / n;
    (a, b)
}

fn csv_to_vec(file_path: &Path) -> Vec<Point> {
    let input = fs::read_to_string(file_path).expect("Should have been able to read a file");
    let lines: Vec<&str> = input.lines().collect();
    let mut coords: Vec<Point> = vec![];
    for line in lines {
        if let Some((x_str, y_str)) = line.split_once(',') {
            let x = x_str.parse().unwrap_or(0.0);
            let y = y_str.parse().unwrap_or(0.0);
            coords.push(Point { x, y });
        }
    }
    coords
}

fn create_three_method_plot(
    file_name: &str,
    dir_name: &str,
    coords: &[Point],
    a_analytical: f64, b_analytical: f64,
    a_gd: f64, b_gd: f64,
    a_rms: f64, b_rms: f64,
) -> Result<(), Box<dyn Error>> {
    let path = format!("{dir_name}/{file_name}");
    let root = BitMapBackend::new(&path, (1200, 480)).into_drawing_area();
    root.fill(&WHITE)?;

    let (min_x, max_x, min_y, max_y) = find_bounds(coords);
    let padding_x = (max_x - min_x) * 0.1;
    let padding_y = (max_y - min_y) * 0.1;
    let x_range = (min_x - padding_x)..(max_x + padding_x);
    let y_range = (min_y - padding_y)..(max_y + padding_y);

    // Split into three equal parts horizontally
    let sub_areas = root.split_evenly((3, 1));

    let line_x_start = min_x - padding_x;
    let line_x_end = max_x + padding_x;

    // Chart 1: Analytical
    {
        let mut chart = ChartBuilder::on(&sub_areas[0])
            .x_label_area_size(50)
            .y_label_area_size(40)
            .margin(5)
            .caption("Analytical", ("sans-serif", 20.0))
            .build_cartesian_2d(x_range.clone(), y_range.clone())?;

        chart.configure_mesh().draw()?;
        chart.draw_series(
            coords.iter().map(|p| Circle::new((p.x, p.y), 2, RED.filled()))
        )?;
        chart.draw_series(LineSeries::new(
            vec![(line_x_start, a_analytical * line_x_start + b_analytical),
                 (line_x_end, a_analytical * line_x_end + b_analytical)],
            &BLUE,
        ))?;
    }

    // Chart 2: GD
    {
        let mut chart = ChartBuilder::on(&sub_areas[1])
            .x_label_area_size(50)
            .y_label_area_size(40)
            .margin(5)
            .caption("Gradient Descent", ("sans-serif", 20.0))
            .build_cartesian_2d(x_range.clone(), y_range.clone())?;

        chart.configure_mesh().draw()?;
        chart.draw_series(
            coords.iter().map(|p| Circle::new((p.x, p.y), 2, RED.filled()))
        )?;
        chart.draw_series(LineSeries::new(
            vec![(line_x_start, a_gd * line_x_start + b_gd),
                 (line_x_end, a_gd * line_x_end + b_gd)],
            &GREEN,
        ))?;
    }

    // Chart 3: RMSProp
    {
        let mut chart = ChartBuilder::on(&sub_areas[2])
            .x_label_area_size(50)
            .y_label_area_size(40)
            .margin(5)
            .caption("RMSProp (γ=0.1)", ("sans-serif", 20.0))
            .build_cartesian_2d(x_range, y_range)?;

        chart.configure_mesh().draw()?;
        chart.draw_series(
            coords.iter().map(|p| Circle::new((p.x, p.y), 2, RED.filled()))
        )?;
        chart.draw_series(LineSeries::new(
            vec![(line_x_start, a_rms * line_x_start + b_rms),
                 (line_x_end, a_rms * line_x_end + b_rms)],
            &BLACK,
        ))?;
    }

    root.present()?;
    Ok(())
}

fn find_bounds(coords: &[Point]) -> (f64, f64, f64, f64) {
    let min_x = coords.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
    let max_x = coords.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
    let min_y = coords.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    let max_y = coords.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
    
    (min_x, max_x, min_y, max_y)
}

