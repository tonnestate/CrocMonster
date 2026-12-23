//! Results and receipts in RustedDuck, committed in one transaction.

use crate::ir::{input_digest, Error as IrError, Hash, Program, Value};
use crate::BitVector;
use rustedduck::database::{DatabaseError, DurableDatabase, Limits, ResultSet, Value as Sql};
use std::path::Path;

/// Identifies one execution and the digest of its stored result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub program: Hash,
    pub inputs: Hash,
    pub result: Hash,
}

#[derive(Debug)]
pub enum Error {
    Ir(IrError),
    Database(DatabaseError),
    /// Stored bytes do not match their receipt, or a repeated run differed.
    Corrupt,
}
impl From<IrError> for Error {
    fn from(e: IrError) -> Self {
        Error::Ir(e)
    }
}
impl From<DatabaseError> for Error {
    fn from(e: DatabaseError) -> Self {
        Error::Database(e)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Ir(e) => e.fmt(f),
            Error::Database(e) => write!(f, "database: {e:?}"),
            Error::Corrupt => f.write_str("stored result does not match its receipt"),
        }
    }
}
impl std::error::Error for Error {}

pub struct Store {
    db: DurableDatabase,
}

// Only hex digits reach SQL text, so no quoting is needed.
// ponytail: hex doubles the stored size; bind blobs once results get large.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    if text.len() % 2 != 0 || !text.is_ascii() {
        return None;
    }
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).ok()).collect()
}

impl Store {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let mut db = DurableDatabase::open(path, Limits::default())?;
        db.execute("CREATE TABLE IF NOT EXISTS croc_result(digest VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)")?;
        db.execute("CREATE TABLE IF NOT EXISTS croc_receipt(program VARCHAR NOT NULL, inputs VARCHAR NOT NULL, result VARCHAR NOT NULL, PRIMARY KEY(program, inputs))")?;
        Ok(Self { db })
    }

    fn text(&mut self, sql: &str) -> Result<Option<String>, Error> {
        match self.db.execute(sql)? {
            ResultSet::Rows { rows, .. } => match rows.as_slice() {
                [] => Ok(None),
                [row] => match row.as_slice() {
                    [Sql::Text(t)] => Ok(Some(t.to_string())),
                    _ => Err(Error::Corrupt),
                },
                _ => Err(Error::Corrupt),
            },
            ResultSet::Affected(_) => Err(Error::Corrupt),
        }
    }

    /// Runs the program and stores result and receipt together.
    /// Repeating an execution returns the same receipt without writing.
    pub fn execute(&mut self, program: &Program, inputs: &[BitVector]) -> Result<Receipt, Error> {
        let bytes = program.run(inputs)?.encode();
        let receipt = Receipt {
            program: program.hash(),
            inputs: input_digest(inputs),
            result: blake3::hash(&bytes).into(),
        };
        let (p, i, r) = (hex(&receipt.program), hex(&receipt.inputs), hex(&receipt.result));
        if let Some(old) =
            self.text(&format!("SELECT result FROM croc_receipt WHERE program='{p}' AND inputs='{i}'"))?
        {
            return if old == r { Ok(receipt) } else { Err(Error::Corrupt) };
        }
        self.db.execute("BEGIN")?;
        let written = self.write(&p, &i, &r, &hex(&bytes));
        match written {
            Ok(()) => {
                self.db.execute("COMMIT")?;
                Ok(receipt)
            }
            Err(e) => {
                self.db.execute("ROLLBACK")?;
                Err(e)
            }
        }
    }

    fn write(&mut self, p: &str, i: &str, r: &str, value: &str) -> Result<(), Error> {
        // Different programs may share one content-addressed result.
        if self.text(&format!("SELECT digest FROM croc_result WHERE digest='{r}'"))?.is_none() {
            self.db.execute(&format!("INSERT INTO croc_result VALUES('{r}','{value}')"))?;
        }
        self.db.execute(&format!("INSERT INTO croc_receipt VALUES('{p}','{i}','{r}')"))?;
        Ok(())
    }

    /// Finds the receipt of an earlier execution without running anything:
    /// the program hash and the input digest are computable in advance.
    pub fn lookup(&mut self, program: &Hash, inputs: &Hash) -> Result<Option<Receipt>, Error> {
        let (p, i) = (hex(program), hex(inputs));
        let Some(r) = self.text(&format!("SELECT result FROM croc_receipt WHERE program='{p}' AND inputs='{i}'"))?
        else {
            return Ok(None);
        };
        let result = unhex(&r).and_then(|b| Hash::try_from(b).ok()).ok_or(Error::Corrupt)?;
        Ok(Some(Receipt { program: *program, inputs: *inputs, result }))
    }

    /// Loads a stored result and checks it against its receipt.
    pub fn load(&mut self, receipt: &Receipt) -> Result<Option<Value>, Error> {
        let (p, i, r) = (hex(&receipt.program), hex(&receipt.inputs), hex(&receipt.result));
        match self.text(&format!("SELECT result FROM croc_receipt WHERE program='{p}' AND inputs='{i}'"))? {
            None => return Ok(None),
            Some(stored) if stored != r => return Err(Error::Corrupt),
            Some(_) => {}
        }
        let value = self
            .text(&format!("SELECT value FROM croc_result WHERE digest='{r}'"))?
            .ok_or(Error::Corrupt)?;
        let bytes = unhex(&value).ok_or(Error::Corrupt)?;
        if Hash::from(blake3::hash(&bytes)) != receipt.result {
            return Err(Error::Corrupt);
        }
        Value::decode(&bytes).map(Some).ok_or(Error::Corrupt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Builder, Limits as IrLimits};

    struct Dir(std::path::PathBuf);
    impl Dir {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!("croc-{name}-{}", std::process::id()));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn db(&self) -> std::path::PathBuf {
            self.0.join("store.rustedduck.db")
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn hamming(width: usize) -> Program {
        let mut p = Builder::new(IrLimits { max_nodes: 8, max_total_bits: 1 << 16 });
        let (a, b) = (p.input(width).unwrap(), p.input(width).unwrap());
        let d = p.xor(a, b).unwrap();
        let n = p.popcount(d).unwrap();
        p.finish(n).unwrap()
    }

    fn inputs() -> [BitVector; 2] {
        [
            BitVector::from_indices(65, &[0, 1, 64]).unwrap(),
            BitVector::from_indices(65, &[1, 2]).unwrap(),
        ]
    }

    fn count(s: &mut Store, table: &str) -> usize {
        match s.db.execute(&format!("SELECT * FROM {table}")).unwrap() {
            ResultSet::Rows { rows, .. } => rows.len(),
            ResultSet::Affected(_) => unreachable!(),
        }
    }

    #[test]
    fn result_and_receipt_survive_reopening() {
        let dir = Dir::new("reopen");
        let receipt = Store::open(dir.db()).unwrap().execute(&hamming(65), &inputs()).unwrap();
        let mut s = Store::open(dir.db()).unwrap();
        assert_eq!(s.load(&receipt).unwrap(), Some(Value::Count(3)));
        // Repetition is idempotent.
        assert_eq!(s.execute(&hamming(65), &inputs()).unwrap(), receipt);
        assert_eq!((count(&mut s, "croc_result"), count(&mut s, "croc_receipt")), (1, 1));
        let absent = Receipt { inputs: [0; 32], ..receipt };
        assert_eq!(s.load(&absent).unwrap(), None);
    }

    #[test]
    fn failed_run_or_write_leaves_nothing() {
        let dir = Dir::new("fail");
        let mut s = Store::open(dir.db()).unwrap();
        assert!(matches!(
            s.execute(&hamming(64), &inputs()),
            Err(Error::Ir(IrError::InputMismatch))
        ));
        assert_eq!((count(&mut s, "croc_result"), count(&mut s, "croc_receipt")), (0, 0));
        // The second insert fails after the first one succeeded.
        s.db.execute("DROP TABLE croc_receipt").unwrap();
        s.db.execute("CREATE TABLE croc_receipt(program VARCHAR, inputs VARCHAR, result VARCHAR, extra VARCHAR)")
            .unwrap();
        assert!(matches!(s.execute(&hamming(65), &inputs()), Err(Error::Database(_))));
        assert_eq!(count(&mut s, "croc_result"), 0);
        drop(s);
        assert_eq!(count(&mut Store::open(dir.db()).unwrap(), "croc_result"), 0);
    }

    #[test]
    fn altered_result_is_detected() {
        let dir = Dir::new("alter");
        let mut s = Store::open(dir.db()).unwrap();
        let receipt = s.execute(&hamming(65), &inputs()).unwrap();
        let other = hex(&Value::Count(4).encode());
        s.db.execute(&format!("UPDATE croc_result SET value='{other}'")).unwrap();
        assert!(matches!(s.load(&receipt), Err(Error::Corrupt)));
        s.db.execute("DELETE FROM croc_result").unwrap();
        assert!(matches!(s.load(&receipt), Err(Error::Corrupt)));
    }

    /// Writer process for the crash test; does nothing in a normal run.
    #[test]
    fn crash_writer() {
        use std::io::Write;
        let Some(path) = std::env::var_os("CROC_CRASH_DB") else { return };
        let mut s = Store::open(path).unwrap();
        let first = count(&mut s, "croc_receipt");
        for n in first.. {
            let on: Vec<usize> = (0..64).filter(|i| n >> i & 1 != 0).collect();
            let input = [BitVector::from_indices(65, &on).unwrap(), BitVector::zero(65)];
            s.execute(&hamming(65), &input).unwrap();
            // Printed only after the commit was acknowledged.
            println!("committed {n}");
            std::io::stdout().flush().unwrap();
        }
    }

    #[test]
    fn killed_writer_loses_no_acknowledged_result() {
        use std::io::{BufRead, BufReader};
        let dir = Dir::new("crash");
        let mut acknowledged = 0;
        for round in 1..=8 {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "store::tests::crash_writer", "--nocapture"])
                .env("CROC_CRASH_DB", dir.db())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
            let mut fresh = 0;
            while fresh < 3 {
                let line = lines.next().expect("writer stopped early").unwrap();
                fresh += usize::from(line.contains("committed "));
            }
            // Vary the point of the kill within the next transactions.
            std::thread::sleep(std::time::Duration::from_micros(700 * round));
            child.kill().unwrap();
            child.wait().unwrap();
            fresh += lines.map_while(Result::ok).filter(|l| l.contains("committed ")).count();
            acknowledged += fresh;
            let mut s = Store::open(dir.db()).unwrap();
            let stored = count(&mut s, "croc_receipt");
            // One further commit may be durable without its acknowledgement.
            assert!(stored == acknowledged || stored == acknowledged + 1, "{stored} vs {acknowledged}");
            acknowledged = stored;
            for n in 0..stored {
                let on: Vec<usize> = (0..64).filter(|i| n >> i & 1 != 0).collect();
                let input = [BitVector::from_indices(65, &on).unwrap(), BitVector::zero(65)];
                let bytes = Value::Count(on.len() as u64).encode();
                let receipt = Receipt {
                    program: hamming(65).hash(),
                    inputs: input_digest(&input),
                    result: blake3::hash(&bytes).into(),
                };
                assert_eq!(s.load(&receipt).unwrap(), Some(Value::Count(on.len() as u64)));
            }
        }
    }
}
