use std::fs;

struct Point {
    x: f64,
    y: f64,
}

fn csv_to_vec() -> Vec<Point> {
    let input = fs::read_to_string("data/1.csv")
        .expect("Should have been able to read a file");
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

fn main() {
    let coords = csv_to_vec();
    let n = coords.len();
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_xy = 0.0;
    let mut sum_x_sqr = 0.0;
    for point in &coords {
        sum_x += point.x;
        sum_y += point.y;
        sum_xy += point.x * point.y;
        sum_x_sqr += point.x * point.x;
    }

    let a = (n as f64 * sum_xy - sum_x * sum_y) / (n as f64 * sum_x_sqr - sum_x * sum_x);
    let b = (sum_y - a * sum_x) / n as f64;
    println!("{a}, {b}");
}
