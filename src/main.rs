use plotters::prelude::*;
use std::{fs, path::Path, time::Instant};

use plotters::prelude::BitMapBackend;

struct Point {
    x: f64,
    y: f64,
}

fn main() {
    // let data_folder = fs::read_dir("data/").unwrap();
    // for entry in data_folder {
    //     let file = entry.unwrap();
    //     let file_path = file.path();
    //     let coords = csv_to_vec(&file_path);
    //
    //     let file_name = file_path
    //         .file_stem()
    //         .and_then(|s| s.to_str())
    //         .unwrap_or("unknown");
    //
    //     let (a_analytical, b_analytical) = analytical_regression(&coords);
    //
    //     let alpha = 0.01;
    //     let epochs = 1000;
    //
    //     // let (a_gd, b_gd) = gradient_descent(&coords, alpha, epochs);
    //     let (a_ag, b_ag) = rmsprop(&coords, alpha, epochs);
    //
    //     println!("{file_name}. Analytical: a = {a_analytical}, b = {b_analytical}");
    //     println!("alpha = {alpha}");
    //     // println!("{file_name}. GD: a = {a_gd}, b = {b_gd}");
    //     println!("{file_name}. RMSProp: a = {a_ag}, b = {b_ag}");
    //     println!("\n");
    //
    //     let plot_name = format!("plot_{file_name}.png");
    //     create_plot(&plot_name, "plots", &coords, a_analytical, b_analytical, a_ag, b_ag)
    //         .expect("Plot should have been created");
    // }
//
//     println!("--------------------------------");
//
    let data_folder = fs::read_dir("bigdata/").unwrap();
    for entry in data_folder {
        let file = entry.unwrap();
        let file_path = file.path();
        let coords = csv_to_vec(&file_path);

        let file_name = file_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");

        let (a_analytical, b_analytical) = analytical_regression(&coords);

        let alpha = 0.1;
        let epochs = 5000;

        // let (a_gd, b_gd) = gradient_descent(&coords, alpha, epochs);
        let (a_ag, b_ag) = rmsprop(&coords, alpha, epochs);

        println!("{file_name}. Analytical: a = {a_analytical}, b = {b_analytical}");
        println!("alpha = {alpha}");
        // println!("{file_name}. GD: a = {a_gd}, b = {b_gd}");
        println!("{file_name}. RMSProp: a = {a_ag}, b = {b_ag}");
        println!("\n");

        let plot_name = format!("plot_{file_name}.png");
        create_plot(&plot_name, "bigplots", &coords, a_analytical, b_analytical, a_ag, b_ag)
            .expect("Plot should have been created");
    }
}

fn rmsprop(coords: &[Point], alpha: f64, epochs: usize) -> (f64, f64) {
    let start = Instant::now();

    let n = coords.len() as f64;
    let mut a = 0.0;
    let mut b = 0.0;
    let mut iterations = 0;

    let mut accum_a = 0.0;
    let mut accum_b = 0.0;

    let gamma = 0.9;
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

    let duration = start.elapsed();
    println!("RMSProp executed for {duration:?} over {iterations} iterations");

    (a, b)
}

fn gradient_descent(coords: &[Point], alpha: f64, epochs: usize) -> (f64, f64) {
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

    let duration = start.elapsed();
    println!("GD executed for {duration:?} over {iterations} iterations");

    (a, b)
}

fn analytical_regression(coords: &[Point]) -> (f64, f64) {
    let start = Instant::now();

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

    let a = (n * sum_xy - sum_x * sum_y) / (n * sum_x_sqr - sum_x * sum_x);
    let b = (sum_y - a * sum_x) / n;

    let duration = start.elapsed();
    println!("Analytical executed for {duration:?}");

    (a, b)
}

fn csv_to_vec(file_path: &Path) -> Vec<Point> {
    let input = fs::read_to_string(file_path).expect("Should have been able to read a file");
    let lines: Vec<&str> = input.lines().collect();
    let mut coords: Vec<Point> = vec![];
    for line in lines {
        let (x, y) = line.split_once(",").unwrap();
        let point = Point {
            x: x.parse().unwrap(),
            y: y.parse().unwrap(),
        };
        coords.push(point);
    }
    coords
}

fn create_plot(
    file_name: &str,
    dir_name: &str,
    coords: &[Point],
    a_analytical: f64,
    b_analytical: f64,
    a_gd: f64,
    b_gd: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    let path = format!("{dir_name}/{file_name}");
    let root = BitMapBackend::new(&path, (800, 480)).into_drawing_area();
    root.fill(&WHITE)?;

    let (min_x, max_x, min_y, max_y) = find_bounds(coords);
    let padding_x = (max_x - min_x) * 0.1;
    let padding_y = (max_y - min_y) * 0.1;
    let x_range = (min_x - padding_x)..(max_x + padding_x);
    let y_range = (min_y - padding_y)..(max_y + padding_y);

    let (left_subroot, right_subroot) = root.split_horizontally(400);

    let mut chart = ChartBuilder::on(&left_subroot)
        .x_label_area_size(50)
        .y_label_area_size(40)
        .margin(5)
        .caption("Linear regression", ("sans-serif", 32.0))
        .build_cartesian_2d(x_range, y_range)?;

    chart.configure_mesh().draw()?;

    chart.draw_series(
        coords
            .iter()
            .map(|point| Circle::new((point.x, point.y), 3, RED.filled())),
    )?;

    let line_x_start = min_x - padding_x;
    let line_x_end = max_x + padding_x;
    chart.draw_series(LineSeries::new(
        vec![
            (line_x_start, a_analytical * line_x_start + b_analytical),
            (line_x_end, a_analytical * line_x_end + b_analytical),
        ],
        &BLUE,
    ))?;

    let x_range = (min_x - padding_x)..(max_x + padding_x);
    let y_range = (min_y - padding_y)..(max_y + padding_y);

    let mut chart = ChartBuilder::on(&right_subroot)
        .x_label_area_size(50)
        .y_label_area_size(40)
        .margin(5)
        .caption("Linear regression", ("sans-serif", 32.0))
        .build_cartesian_2d(x_range, y_range)?;

    chart.configure_mesh().draw()?;

    chart.draw_series(
        coords
            .iter()
            .map(|point| Circle::new((point.x, point.y), 3, RED.filled())),
    )?;
    chart.draw_series(LineSeries::new(
        vec![
            (line_x_start, a_gd * line_x_start + b_gd),
            (line_x_end, a_gd * line_x_end + b_gd),
        ],
        &GREEN,
    ))?;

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

