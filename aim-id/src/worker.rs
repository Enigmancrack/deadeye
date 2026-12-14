//! Dedicated-thread ArcFace worker.
//!
//! ArcFace (fp32, never quantised, 4 intra-op threads = measured optimum) takes
//! ~42 ms p50 on the target laptop, so it must never run on the MediaPipe detect
//! thread. [`FaceEmbedderWorker`] owns the ONNX session on its own thread
//! (`aim-id-arcface`), receives requests through a latest-wins slot and exposes a
//! non-blocking `submit` / `try_recv` interface:
//!
//! * `submit` never blocks on inference; if a request is still pending it is
//!   replaced and dropped (stale-frame tolerant, the caller only wants the
//!   newest frame embedded).
//! * Results are tagged with the caller's sequence number so the pipeline can
//!   discard anything older than the current frame.

use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use aim_core::LandmarkSet;
use aim_vision::Bgr;

use crate::{FaceEmbedder, IdError, IdResult};

/// Request submitted to the worker thread.
#[derive(Clone)]
pub struct EmbedRequest {
    /// Caller sequence number (e.g. frame index) propagated to the result.
    pub seq: u64,
    /// Full BGR frame (shared, not copied).
    pub frame: Arc<Bgr>,
    /// All 478 landmarks for the frame.
    pub landmarks: Arc<LandmarkSet>,
    /// Frame width in pixels (for landmark scaling).
    pub width: f32,
    /// Frame height in pixels (for landmark scaling).
    pub height: f32,
}

impl EmbedRequest {
    /// Build a request.
    #[must_use]
    pub fn new(
        seq: u64,
        frame: Arc<Bgr>,
        landmarks: Arc<LandmarkSet>,
        width: f32,
        height: f32,
    ) -> Self {
        Self {
            seq,
            frame,
            landmarks,
            width,
            height,
        }
    }
}

/// Result produced by the worker thread.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbedResult {
    /// Sequence number of the originating [`EmbedRequest`].
    pub seq: u64,
    /// L2-normalised 512-d embedding, or `None` when alignment/embedding returned none.
    pub embedding: Option<Vec<f32>>,
    /// Error description if ONNX Runtime failed.
    pub error: Option<String>,
}

#[derive(Default)]
struct State {
    pending: Option<EmbedRequest>,
    stop: bool,
}

type SharedState = Arc<(Mutex<State>, Condvar)>;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn run_loop<F>(state: &SharedState, tx: Sender<EmbedResult>, mut process: F)
where
    F: FnMut(&EmbedRequest) -> EmbedResult,
{
    let (lock_m, cv) = &**state;
    loop {
        let req = {
            let mut guard = lock(lock_m);
            loop {
                if guard.stop {
                    return;
                }
                if let Some(req) = guard.pending.take() {
                    break req;
                }
                guard = cv
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        let result = process(&req);
        if tx.send(result).is_err() {
            return;
        }
    }
}

/// Own-thread ArcFace embedder.
pub struct FaceEmbedderWorker {
    state: SharedState,
    results: Receiver<EmbedResult>,
    handle: Option<JoinHandle<()>>,
}

impl FaceEmbedderWorker {
    /// Spawn the worker thread and load the ArcFace model on it.
    ///
    /// Blocks only until the model session is ready (start-up), never per frame.
    ///
    /// # Errors
    /// If the thread cannot spawn or the model/library cannot be loaded.
    pub fn spawn(model_path: impl AsRef<Path>) -> IdResult<Self> {
        let path = model_path.as_ref().to_path_buf();
        let state: SharedState = Arc::new((Mutex::new(State::default()), Condvar::new()));
        let (init_tx, init_rx) = mpsc::sync_channel::<IdResult<()>>(1);
        let (res_tx, res_rx) = mpsc::channel();
        let state_thread = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name("aim-id-arcface".to_string())
            .spawn(move || {
                let mut embedder = match FaceEmbedder::new(&path) {
                    Ok(e) => {
                        let _ = init_tx.send(Ok(()));
                        e
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                run_loop(&state_thread, res_tx, move |req| {
                    match embedder.embed_frame(&req.frame, &req.landmarks, req.width, req.height) {
                        Ok(embedding) => EmbedResult {
                            seq: req.seq,
                            embedding,
                            error: None,
                        },
                        Err(e) => EmbedResult {
                            seq: req.seq,
                            embedding: None,
                            error: Some(e.to_string()),
                        },
                    }
                });
            })
            .map_err(|e| IdError::Io(e.to_string()))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                state,
                results: res_rx,
                handle: Some(handle),
            }),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => {
                let _ = handle.join();
                Err(IdError::Io(
                    "ArcFace worker thread exited during initialization".into(),
                ))
            }
        }
    }

    /// Load the model from the default resolver (`AIM_ARCFACE_MODEL`, `~/.aim_models`).
    ///
    /// # Errors
    /// Same as [`FaceEmbedderWorker::spawn`].
    pub fn spawn_default() -> IdResult<Self> {
        Self::spawn(crate::runtime::resolve_arcface_path())
    }

    #[cfg(test)]
    fn spawn_mock<F>(process: F) -> Self
    where
        F: FnMut(&EmbedRequest) -> EmbedResult + Send + 'static,
    {
        let state: SharedState = Arc::new((Mutex::new(State::default()), Condvar::new()));
        let (res_tx, res_rx) = mpsc::channel();
        let state_thread = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name("aim-id-arcface-mock".to_string())
            .spawn(move || run_loop(&state_thread, res_tx, process))
            .expect("spawn mock worker");
        Self {
            state,
            results: res_rx,
            handle: Some(handle),
        }
    }

    /// Submit a request without blocking.
    ///
    /// Returns `true` when an older pending (not yet started) request was
    /// dropped because it was replaced by this one.
    pub fn submit(&self, req: EmbedRequest) -> bool {
        let (lock_m, cv) = &*self.state;
        let mut guard = lock(lock_m);
        if guard.stop {
            return false;
        }
        let replaced = guard.pending.is_some();
        guard.pending = Some(req);
        cv.notify_one();
        replaced
    }

    /// Non-blocking receive of the next result.
    #[must_use]
    pub fn try_recv(&self) -> Option<EmbedResult> {
        self.results.try_recv().ok()
    }

    /// Non-blocking drain that returns only the newest queued result.
    #[must_use]
    pub fn try_recv_latest(&self) -> Option<EmbedResult> {
        let mut latest = None;
        while let Ok(r) = self.results.try_recv() {
            latest = Some(r);
        }
        latest
    }

    /// Blocking receive of the next result (`None` if the worker stopped).
    #[must_use]
    pub fn recv(&self) -> Option<EmbedResult> {
        self.results.recv().ok()
    }

    /// Receive with a timeout (`None` on timeout or when the worker stopped).
    #[must_use]
    pub fn recv_timeout(&self, timeout: Duration) -> Option<EmbedResult> {
        self.results.recv_timeout(timeout).ok()
    }

    /// Stop the worker thread and wait for it to finish.
    pub fn shutdown(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        {
            let (lock_m, cv) = &*self.state;
            let mut guard = lock(lock_m);
            guard.stop = true;
            guard.pending = None;
            cv.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for FaceEmbedderWorker {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(seq: u64) -> EmbedRequest {
        EmbedRequest::new(
            seq,
            Arc::new(Bgr::new(2, 2)),
            Arc::new(LandmarkSet::new()),
            2.0,
            2.0,
        )
    }

    #[test]
    fn submit_replaces_pending_and_skips_stale_frames() {
        let (started_tx, started_rx) = mpsc::channel();
        let (gate_tx, gate_rx) = mpsc::channel::<()>();
        let gate_rx = Arc::new(Mutex::new(gate_rx));
        let worker = FaceEmbedderWorker::spawn_mock(move |r| {
            if r.seq == 1 {
                let _ = started_tx.send(());
                let _ = lock(&gate_rx).recv();
            }
            EmbedResult {
                seq: r.seq,
                embedding: Some(vec![r.seq as f32]),
                error: None,
            }
        });

        assert!(!worker.submit(req(1)), "empty slot -> not replaced");
        started_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker started seq 1");
        // While seq 1 is in flight, seq 2 is queued and then replaced by seq 3.
        assert!(!worker.submit(req(2)));
        assert!(worker.submit(req(3)), "seq 2 must be dropped as stale");
        gate_tx.send(()).expect("release gate");

        let first = worker
            .recv_timeout(Duration::from_secs(2))
            .expect("result seq 1");
        assert_eq!(first.seq, 1);
        let second = worker
            .recv_timeout(Duration::from_secs(2))
            .expect("result seq 3");
        assert_eq!(second.seq, 3);
        assert_eq!(second.embedding, Some(vec![3.0]));
        assert!(
            worker.try_recv().is_none(),
            "stale seq 2 must never be produced"
        );
        worker.shutdown();
    }

    #[test]
    fn try_recv_latest_drains_to_newest() {
        let worker = FaceEmbedderWorker::spawn_mock(|r| EmbedResult {
            seq: r.seq,
            embedding: Some(vec![]),
            error: None,
        });
        for seq in 1..=3 {
            assert!(!worker.submit(req(seq)));
            let got = worker.recv_timeout(Duration::from_secs(2)).expect("result");
            assert_eq!(got.seq, seq);
        }
        assert!(worker.try_recv_latest().is_none());
        worker.shutdown();
    }

    #[test]
    fn spawn_reports_missing_model() {
        let err = FaceEmbedderWorker::spawn("/nonexistent/arcface.onnx")
            .err()
            .expect("err");
        assert!(matches!(err, IdError::ModelNotFound(_)));
    }
}
