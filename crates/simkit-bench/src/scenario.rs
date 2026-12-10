//! Scenario files (spec §11.1).

use crate::Error;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Determinism,
    Measure,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum InputSpec {
    /// `Input::default()` for every player.
    #[default]
    Default,
    /// A Rust bot registered with the sim. `script` is accepted only to give a
    /// clear error: Lua bots would call the platform libm and break §16.
    #[serde(alias = "scripted")]
    Bot {
        name: Option<String>,
        script: Option<String>,
    },
    /// Inputs from a `.simrep`.
    Recorded {
        path: String,
    },
    Live,
    Net,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ConfigSpec {
    Path(String),
    Inline(toml::Table),
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Track {
    #[serde(default)]
    pub track: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsSpec {
    #[serde(default)]
    pub exact: Track,
    #[serde(default)]
    pub timed: Track,
}

fn one() -> u8 {
    1
}
fn sixty() -> u64 {
    60
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    pub sim: String,
    #[serde(default)]
    pub seed: u64,
    pub ticks: u64,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default = "one")]
    pub players: u8,
    #[serde(default)]
    pub input: InputSpec,
    pub config: Option<ConfigSpec>,
    /// Span budgets in milliseconds.
    #[serde(default)]
    pub budgets: BTreeMap<String, f64>,
    #[serde(default)]
    pub metrics: MetricsSpec,
    #[serde(default = "sixty")]
    pub checkpoint_every: u64,
    #[serde(default)]
    pub snapshot_every: u64,
    /// Netcode settings, read by `simkit net`.
    pub net: Option<toml::Table>,
    /// Directory relative paths resolve against.
    #[serde(skip)]
    pub base_dir: PathBuf,
}

impl Scenario {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut s: Scenario =
            toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        s.base_dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        Ok(s)
    }

    pub fn parse(text: &str) -> Result<Self, Error> {
        Ok(toml::from_str(text)?)
    }

    pub fn resolve(&self, rel: &str) -> PathBuf {
        self.base_dir.join(rel)
    }

    /// The sim config as a TOML table (empty if none: sims use serde defaults).
    pub fn config_table(&self) -> Result<toml::Table, Error> {
        Ok(match &self.config {
            None => toml::Table::new(),
            Some(ConfigSpec::Inline(t)) => t.clone(),
            Some(ConfigSpec::Path(p)) => {
                let path = self.resolve(p);
                toml::from_str(
                    &std::fs::read_to_string(&path)
                        .map_err(|e| format!("{}: {e}", path.display()))?,
                )?
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_spec_example_shape() {
        let s = Scenario::parse(
            r#"
            name = "flock"
            sim = "boids"
            seed = 42
            ticks = 36_000
            mode = "measure"
            input = { kind = "bot", name = "wander" }
            [config]
            agents = 100
            [budgets]
            frame = 16.6
            [metrics.exact]
            track = ["avg_speed"]
            [net]
            session = "rollback"
            "#,
        )
        .unwrap();
        assert_eq!((s.mode, s.ticks, s.players), (Mode::Measure, 36_000, 1));
        assert!(matches!(s.input, InputSpec::Bot { name: Some(ref n), .. } if n == "wander"));
        assert_eq!(s.config_table().unwrap()["agents"].as_integer(), Some(100));
        assert!(Scenario::parse("name='x'\nsim='y'\nticks=1\ntypo=1").is_err());
    }
}
