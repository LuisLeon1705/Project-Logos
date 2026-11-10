//! # Module: `snake_corpus`
//! Progressive curriculum of Rust Snake Game components and full compilable program
//! for teaching Project-Logos how to structure, synthesize, and emit a complete Rust application.

/// Progressive sub-modules explaining each part of the Snake architecture in Rust,
/// followed by the complete unified program enclosed in `[SNAKE_START]` .. `[SNAKE_END]`.
pub const SNAKE_CURRICULUM_MODULES: &[&str] = &[
    // Module 1: Data Structures & Direction Enum
    "// [Snake Module 1: Coordinates and Direction]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir { Up, Down, Left, Right }

#[derive(Clone, Copy, PartialEq, Eq)]
struct Pos { x: i32, y: i32 }
",
    // Module 2: Deterministic Food & Game State
    "// [Snake Module 2: Game State and Deterministic Chaos Food]
use std::collections::VecDeque;

struct SnakeGame {
    width: i32,
    height: i32,
    body: VecDeque<Pos>,
    dir: Dir,
    food: Pos,
    score: u32,
    chaos_seed: u64,
    alive: bool,
}
",
    // Module 3: Auto-Pilot & Collision Logic
    "// [Snake Module 3: Autonomous Navigation and Step Logic]
impl SnakeGame {
    fn next_chaos(&mut self) -> u64 {
        self.chaos_seed ^= self.chaos_seed << 13;
        self.chaos_seed ^= self.chaos_seed >> 7;
        self.chaos_seed ^= self.chaos_seed << 17;
        self.chaos_seed
    }

    fn choose_direction(&mut self) {
        let head = self.body[0];
        if head.x < self.food.x && self.dir != Dir::Left {
            self.dir = Dir::Right;
        } else if head.x > self.food.x && self.dir != Dir::Right {
            self.dir = Dir::Left;
        } else if head.y < self.food.y && self.dir != Dir::Up {
            self.dir = Dir::Down;
        } else if head.y > self.food.y && self.dir != Dir::Down {
            self.dir = Dir::Up;
        }
    }
}
",
    // Complete Unified Compilable Program (Target for Full Program Synthesis)
    FULL_SNAKE_PROGRAM,
];

/// Complete, self-contained, zero-dependency Rust Snake game that compiles cleanly with `rustc`
/// and runs an animated ASCII Snake simulation in the terminal.
pub const FULL_SNAKE_PROGRAM: &str = r#"// Project-Logos Autonomous Program Synthesis: Rust Terminal Snake
use std::collections::VecDeque;
use std::thread;
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Pos {
    x: i32,
    y: i32,
}

struct SnakeGame {
    width: i32,
    height: i32,
    body: VecDeque<Pos>,
    dir: Dir,
    food: Pos,
    score: u32,
    steps: u32,
    chaos: u64,
    alive: bool,
}

impl SnakeGame {
    fn new(width: i32, height: i32) -> Self {
        let mut body = VecDeque::new();
        body.push_back(Pos { x: width / 2, y: height / 2 });
        body.push_back(Pos { x: width / 2 - 1, y: height / 2 });
        body.push_back(Pos { x: width / 2 - 2, y: height / 2 });
        Self {
            width,
            height,
            body,
            dir: Dir::Right,
            food: Pos { x: width / 3, y: height / 3 },
            score: 0,
            steps: 0,
            chaos: 0x9E37_79B9_7F4A_7C15,
            alive: true,
        }
    }

    fn next_chaos(&mut self) -> u64 {
        self.chaos ^= self.chaos << 13;
        self.chaos ^= self.chaos >> 7;
        self.chaos ^= self.chaos << 17;
        self.chaos
    }

    fn spawn_food(&mut self) {
        loop {
            let rx = (self.next_chaos() % (self.width as u64 - 2)) as i32 + 1;
            let ry = (self.next_chaos() % (self.height as u64 - 2)) as i32 + 1;
            let candidate = Pos { x: rx, y: ry };
            if !self.body.iter().any(|&p| p == candidate) {
                self.food = candidate;
                break;
            }
        }
    }

    fn is_safe(&self, p: Pos) -> bool {
        p.x > 0
            && p.x < self.width - 1
            && p.y > 0
            && p.y < self.height - 1
            && !self.body.iter().any(|&b| b == p)
    }

    fn ai_steer(&mut self) {
        let head = self.body[0];
        let candidates = [
            (Dir::Right, Pos { x: head.x + 1, y: head.y }),
            (Dir::Left, Pos { x: head.x - 1, y: head.y }),
            (Dir::Down, Pos { x: head.x, y: head.y + 1 }),
            (Dir::Up, Pos { x: head.x, y: head.y - 1 }),
        ];

        let mut best_dir = self.dir;
        let mut best_dist = i32::MAX;
        for &(d, next_p) in &candidates {
            if self.is_safe(next_p) {
                let dist = (next_p.x - self.food.x).abs() + (next_p.y - self.food.y).abs();
                if dist < best_dist {
                    best_dist = dist;
                    best_dir = d;
                }
            }
        }
        self.dir = best_dir;
    }

    fn step(&mut self) {
        self.ai_steer();
        let head = self.body[0];
        let next = match self.dir {
            Dir::Up => Pos { x: head.x, y: head.y - 1 },
            Dir::Down => Pos { x: head.x, y: head.y + 1 },
            Dir::Left => Pos { x: head.x - 1, y: head.y },
            Dir::Right => Pos { x: head.x + 1, y: head.y },
        };

        if !self.is_safe(next) {
            self.alive = false;
            return;
        }

        self.body.push_front(next);
        if next == self.food {
            self.score += 10;
            self.spawn_food();
        } else {
            self.body.pop_back();
        }
        self.steps += 1;
    }

    fn render(&self) {
        let mut frame = String::with_capacity(((self.width + 2) * (self.height + 2)) as usize);
        frame.push_str(&format!(
            "\n=== PROJECT-LOGOS SNAKE [Step: {:>3} | Score: {:>3} | Len: {:>2}] ===\n",
            self.steps,
            self.score,
            self.body.len()
        ));
        for y in 0..self.height {
            for x in 0..self.width {
                let p = Pos { x, y };
                if y == 0 || y == self.height - 1 || x == 0 || x == self.width - 1 {
                    frame.push('#');
                } else if p == self.body[0] {
                    frame.push('@');
                } else if self.body.iter().skip(1).any(|&b| b == p) {
                    frame.push('o');
                } else if p == self.food {
                    frame.push('*');
                } else {
                    frame.push(' ');
                }
            }
            frame.push('\n');
        }
        print!("{}", frame);
    }
}

fn main() {
    let mut game = SnakeGame::new(36, 12);
    for _ in 0..30 {
        if !game.alive {
            break;
        }
        game.step();
        if game.steps % 5 == 0 || game.steps == 1 {
            game.render();
            thread::sleep(Duration::from_millis(40));
        }
    }
    println!(
        "[Snake Finished] Final Score: {} | Final Length: {} | Alive: {}",
        game.score,
        game.body.len(),
        game.alive
    );
}
"#;
