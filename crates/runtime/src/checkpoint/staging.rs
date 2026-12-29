//! Only a writer holding the job lock may reclaim its own abandoned IPC files.
//! Installed generations, unmarked directories and unexpected contents survive.
use super::*;

const OWNER: &str = "stage.owner";

fn identity(job: &str, name: &str) -> String {
    format!("tg-checkpoint-stage-v1\n{job}\n{name}\n")
}

pub(super) fn create(work: &WorkDir, job: &str) -> Result<PathBuf> {
    let stage = staging_dir(work.path())?;
    let name = stage
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::Internal("missing checkpoint stage name".into()))?;
    write_new(&stage.join(OWNER), identity(job, name).as_bytes())?;
    sync_directory(&stage)?;
    Ok(stage)
}

pub(super) fn acquire(root: &Path, job: &str) -> Result<WorkDir> {
    let work = WorkDir::acquire(root, job)?;
    for entry in fs::read_dir(work.path())? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str().filter(|name| name.starts_with(".stage-")) else {
            continue;
        };
        let stage = entry.path();
        if check_entry(&stage, true).is_err() {
            continue;
        }
        let marker = stage.join(OWNER);
        let expected = identity(job, name);
        if check_entry(&marker, false).is_err()
            || fs::metadata(&marker)?.len() != expected.len() as u64
            || fs::read(&marker)? != expected.as_bytes()
        {
            continue;
        }
        let mut files = Vec::with_capacity(3);
        let mut owned = true;
        for child in fs::read_dir(&stage)? {
            let child = child?;
            let file = child.file_name();
            let path = child.path();
            if check_entry(&path, false).is_err() {
                owned = false;
                break;
            }
            match file.to_str() {
                Some(OWNER) => {}
                Some(name) if FILES.contains(&name) || name == "commit.tmp" => files.push(path),
                _ => {
                    owned = false;
                    break;
                }
            }
        }
        if !owned {
            continue;
        }
        // Keep the marker until every data file is gone. A crash can retry.
        // No recursive deletion, even after the allowlist has been checked.
        for file in files {
            fs::remove_file(file)?;
        }
        fs::remove_file(marker)?;
        fs::remove_dir(&stage)?;
        sync_directory(work.path())?;
    }
    Ok(work)
}
