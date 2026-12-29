//! Infrastructure-grade API Key & cluster Join Token access control for `tidegraphd`.
//!
//! Design rationale:
//! - Separates client/multi-tenant API authorization (`TIDEGRAPH_TOKEN` master key, optional
//!   `TIDEGRAPH_READONLY_TOKEN`, and dynamically minted `tg_<8hex_id>_<32hex_secret>` scoped keys)
//!   from peer-to-peer cluster worker communication (`TIDEGRAPH_JOIN_TOKEN` / `tgj_<48hex>`).
//! - Avoids heavy web-backend policy interpreters on the RPC hot path by combining:
//!   1. `RustCrypto` (`sha2::Sha256` + `subtle::ConstantTimeEq` + `zeroize::Zeroizing`) so raw
//!      sub-token secrets are never persisted on disk and comparisons never leak length or timing;
//!   2. `bitflags` (`ApiPermissions`) for single-instruction capability checks (`read`, `write`,
//!      `admin`, `token_manage`);
//!   3. `globset` (`GlobSet` compiled deterministic automata) for prefix/wildcard multi-tenant
//!      space isolation (e.g. `["tenant_a:*"]`, `["acme:cmdb", "shared:*"]`, or `["*"]`);
//!   4. `arc_swap::ArcSwap` lock-free lookup table indexed by the 8-hex public key ID (`< 50 ns`
//!      per RPC with zero mutex contention on reads).

#![allow(clippy::result_large_err)]

use std::net::IpAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use ahash::AHashMap;
use arc_swap::ArcSwap;
use bitflags::bitflags;
use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tonic::{Request, Status};
use zeroize::Zeroizing;

use tg_core::{Error, LocalMetaStore, Result, StoredApiToken};

/// Prefix for dynamically issued business/tenant API keys (`tg_<8hex_id>_<32hex_secret>`).
pub const BUSINESS_TOKEN_PREFIX: &str = "tg_";

/// Prefix for dedicated multi-node distributed worker join tokens (`tgj_<48hex>`).
pub const JOIN_TOKEN_PREFIX: &str = "tgj_";

bitflags! {
    /// Fine-grained capability flags evaluated in a single bitwise instruction.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ApiPermissions: u32 {
        /// Query subgraphs (`ContextSubgraph`, `CausalSubgraph`), run read-only Flight `DoGet`
        /// operators, resolve node IDs, and inspect permitted spaces.
        const READ         = 0b0001;
        /// Push incremental delta mutations (`ApplyDelta`, `DoPut` append), intern new node keys,
        /// and trigger `SyncSpaceDelta` watermark catch-up on permitted spaces.
        const WRITE        = 0b0010;
        /// Mount, replace, compact, hibernate, unmount spaces, or execute `RunPGPipeline`
        /// within permitted space glob patterns.
        const ADMIN        = 0b0100;
        /// Mint, list, and revoke scoped `tg_...` API tokens (exclusive to Master Token).
        const TOKEN_MANAGE = 0b1000;

        const ROLE_READ   = Self::READ.bits();
        const ROLE_WRITE  = Self::READ.bits() | Self::WRITE.bits();
        const ROLE_ADMIN  = Self::READ.bits() | Self::WRITE.bits() | Self::ADMIN.bits();
        const ROLE_MASTER = Self::READ.bits() | Self::WRITE.bits() | Self::ADMIN.bits() | Self::TOKEN_MANAGE.bits();
    }
}

impl ApiPermissions {
    /// Parse `"read"`, `"write"`, or `"admin"` into canonical role name and bitmask.
    pub fn parse_role(raw: &str) -> Result<(&'static str, Self)> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "read" | "reader" | "readonly" | "ro" => Ok(("read", Self::ROLE_READ)),
            "write" | "writer" | "readwrite" | "rw" => Ok(("write", Self::ROLE_WRITE)),
            "admin" | "space_admin" | "space-admin" => Ok(("admin", Self::ROLE_ADMIN)),
            other => Err(Error::InvalidArgument(format!(
                "invalid token role '{}' (expected 'read', 'write', or 'admin')",
                other
            ))),
        }
    }
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn sha256_bytes(secret: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(secret.as_bytes());
    hasher.finalize().into()
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode_32(hex_str: &str) -> Option<[u8; 32]> {
    let raw = hex_str.trim().as_bytes();
    if raw.len() != 64 {
        return None;
    }
    let mut out = [0_u8; 32];
    for (idx, pair) in raw.as_chunks::<2>().0.iter().enumerate() {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out[idx] = ((hi << 4) | lo) as u8;
    }
    Some(out)
}

fn random_hex(num_bytes: usize) -> Result<String> {
    let mut buf = vec![0_u8; num_bytes];
    getrandom::getrandom(&mut buf)
        .map_err(|e| Error::Internal(format!("OS CSPRNG getrandom failed: {}", e)))?;
    let s = hex_encode(&buf);
    buf.fill(0);
    Ok(s)
}

/// Generate a fresh high-entropy cluster worker join token (`tgj_<48hex>`, 192 bits of entropy).
pub fn generate_join_token() -> Result<String> {
    Ok(format!("{}{}", JOIN_TOKEN_PREFIX, random_hex(24)?))
}

/// Normalize user-supplied space patterns into safe `globset` patterns.
///
/// Examples:
/// - `""` or `"*"` -> `"*"`
/// - `"tenant_a:"` -> `"tenant_a:*"` (trailing delimiter automatically scopes all spaces under prefix)
/// - `"tenant_a:*"` -> `"tenant_a:*"`
/// - `"acme:cmdb"` -> `"acme:cmdb"` (exact space match)
pub fn normalize_space_patterns(patterns: &[String]) -> Result<Vec<String>> {
    if patterns.is_empty() {
        return Ok(vec!["*".to_string()]);
    }
    let mut out = Vec::with_capacity(patterns.len());
    for raw in patterns {
        let t = raw.trim();
        if t.is_empty() || t == "*" {
            return Ok(vec!["*".to_string()]);
        }
        let norm = if t.ends_with(':') || t.ends_with('/') {
            format!("{}*", t)
        } else {
            t.to_string()
        };
        // Validate glob syntax upfront so malformed patterns fail at creation time:
        let _ = GlobBuilder::new(&norm)
            .literal_separator(false)
            .build()
            .map_err(|e| {
                Error::InvalidArgument(format!("invalid space glob pattern '{}': {}", raw, e))
            })?;
        if !out.contains(&norm) {
            out.push(norm);
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct CompiledSpaceScope {
    allow_all: bool,
    glob_set: GlobSet,
}

impl CompiledSpaceScope {
    fn compile(patterns: &[String]) -> Result<Self> {
        if patterns.is_empty() || patterns.iter().any(|p| p == "*") {
            return Ok(Self {
                allow_all: true,
                glob_set: GlobSet::empty(),
            });
        }
        let mut builder = GlobSetBuilder::new();
        for pat in patterns {
            let glob = GlobBuilder::new(pat)
                .literal_separator(false)
                .build()
                .map_err(|e| {
                    Error::InvalidArgument(format!("invalid space glob pattern '{}': {}", pat, e))
                })?;
            builder.add(glob);
        }
        let glob_set = builder
            .build()
            .map_err(|e| Error::InvalidArgument(format!("failed to compile GlobSet: {}", e)))?;
        Ok(Self {
            allow_all: false,
            glob_set,
        })
    }

    #[inline]
    fn allows(&self, space_id: &str) -> bool {
        self.allow_all || self.glob_set.is_match(space_id.trim())
    }
}

#[derive(Clone, Debug)]
struct CompiledTokenEntry {
    meta: StoredApiToken,
    secret_sha256: [u8; 32],
    perms: ApiPermissions,
    scope: CompiledSpaceScope,
}

/// Verified caller identity attached after constant-time authentication.
#[derive(Clone, Debug)]
pub struct VerifiedPrincipal {
    pub principal_id: String,
    pub perms: ApiPermissions,
    scope: Option<CompiledSpaceScope>,
}

impl VerifiedPrincipal {
    /// True if this principal holds all bits in `required`.
    #[inline]
    pub fn has_permission(&self, required: ApiPermissions) -> bool {
        self.perms.contains(required)
    }

    /// True if this principal is permitted to see or operate on `space_id`.
    #[inline]
    pub fn allows_space(&self, space_id: &str) -> bool {
        match self.scope {
            None => true,
            Some(ref sc) => sc.allows(space_id),
        }
    }
}

/// Newly minted API token returned once at creation time (`raw_token` is never stored on disk).
#[derive(Clone, Debug)]
pub struct IssuedApiToken {
    pub raw_token: String,
    pub record: StoredApiToken,
}

/// Configuration for [`AuthManager`].
#[derive(Clone, Debug, Default)]
pub struct AuthConfig {
    /// Primary administrative secret (`TIDEGRAPH_TOKEN` / `--token`).
    pub master_token: Option<String>,
    /// Optional static global read-only secret (`TIDEGRAPH_READONLY_TOKEN` / `--readonly-token`).
    pub readonly_token: Option<String>,
    /// Independent cluster worker mesh secret (`TIDEGRAPH_JOIN_TOKEN` / `--join-token`).
    pub join_token: Option<String>,
    /// Optional filesystem sandbox root (`--data-dir`, defaults to `--cache-dir` in `tidegraphd`)
    /// constraining all RPC-supplied local file read/write paths.
    pub data_sandbox_dir: Option<PathBuf>,
    /// Block outbound cloud-metadata SSRF hosts (`169.254.169.254`, etc.) in RPC URIs/DSNs.
    pub block_ssrf_metadata: bool,
}

/// Lock-free multi-tier API Key & independent Join Token gatekeeper for `tidegraphd`.
pub struct AuthManager {
    master_sha256: Option<[u8; 32]>,
    readonly_sha256: Option<[u8; 32]>,
    join_sha256: Option<[u8; 32]>,
    tokens: ArcSwap<AHashMap<String, CompiledTokenEntry>>,
    write_lock: Mutex<()>,
    meta_store: Option<LocalMetaStore>,
    data_sandbox_dir: Option<PathBuf>,
    block_ssrf_metadata: bool,
    rpc_requests_total: AtomicU64,
    rpc_auth_denied_total: AtomicU64,
}

impl AuthManager {
    /// Build an [`AuthManager`] and preload any persisted scoped API keys from `meta_store`.
    pub fn new(cfg: AuthConfig, meta_store: Option<LocalMetaStore>) -> Result<Arc<Self>> {
        let master_sha256 = cfg
            .master_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sha256_bytes);
        let readonly_sha256 = cfg
            .readonly_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sha256_bytes);
        let join_sha256 = cfg
            .join_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sha256_bytes);

        let mut initial_map = AHashMap::new();
        if let Some(ref store) = meta_store
            && let Ok(stored_list) = store.list_api_tokens()
        {
            for rec in stored_list {
                if let Some(compiled) = Self::compile_stored_record(rec) {
                    initial_map.insert(compiled.meta.id.clone(), compiled);
                }
            }
        }

        Ok(Arc::new(Self {
            master_sha256,
            readonly_sha256,
            join_sha256,
            tokens: ArcSwap::from_pointee(initial_map),
            write_lock: Mutex::new(()),
            meta_store,
            data_sandbox_dir: cfg.data_sandbox_dir,
            block_ssrf_metadata: cfg.block_ssrf_metadata,
            rpc_requests_total: AtomicU64::new(0),
            rpc_auth_denied_total: AtomicU64::new(0),
        }))
    }

    /// Construct an [`AuthManager`] with an optional primary Master Token (`TIDEGRAPH_TOKEN`).
    pub fn from_optional_token(
        token: Option<String>,
        meta_store: Option<LocalMetaStore>,
    ) -> Arc<Self> {
        let clean = token.filter(|s| !s.trim().is_empty());
        let cfg = AuthConfig {
            master_token: clean,
            readonly_token: None,
            join_token: None,
            data_sandbox_dir: None,
            block_ssrf_metadata: true,
        };
        Self::new(cfg, meta_store).unwrap_or_else(|_| {
            Arc::new(Self {
                master_sha256: None,
                readonly_sha256: None,
                join_sha256: None,
                tokens: ArcSwap::from_pointee(AHashMap::new()),
                write_lock: Mutex::new(()),
                meta_store: None,
                data_sandbox_dir: None,
                block_ssrf_metadata: true,
                rpc_requests_total: AtomicU64::new(0),
                rpc_auth_denied_total: AtomicU64::new(0),
            })
        })
    }

    fn compile_stored_record(rec: StoredApiToken) -> Option<CompiledTokenEntry> {
        let secret_sha256 = hex_decode_32(&rec.secret_sha256_hex)?;
        let (_, perms) = ApiPermissions::parse_role(&rec.role).ok()?;
        let scope = CompiledSpaceScope::compile(&rec.space_patterns).ok()?;
        Some(CompiledTokenEntry {
            meta: rec,
            secret_sha256,
            perms,
            scope,
        })
    }

    /// True if any business/client authentication token (`master_token` or `readonly_token`)
    /// or worker `join_token` is configured.
    #[inline]
    pub fn is_auth_enabled(&self) -> bool {
        self.master_sha256.is_some() || self.readonly_sha256.is_some() || self.join_sha256.is_some()
    }

    /// Human-readable summary of active authentication mode for startup logs.
    pub fn mode_summary(&self) -> &'static str {
        match (
            self.master_sha256.is_some(),
            self.join_sha256.is_some(),
            self.readonly_sha256.is_some(),
        ) {
            (true, true, _) => "scoped-bearer+join-token",
            (true, false, true) => "scoped-bearer+readonly",
            (true, false, false) => "scoped-bearer",
            (false, true, _) => "worker-join-only",
            (false, false, true) => "readonly-only",
            (false, false, false) => "open-loopback",
        }
    }

    /// Cumulative RPC authorization checks performed.
    #[inline]
    pub fn rpc_requests_total(&self) -> u64 {
        self.rpc_requests_total.load(Ordering::Relaxed)
    }

    /// Cumulative RPC requests rejected with `Unauthenticated` or `PermissionDenied`.
    #[inline]
    pub fn rpc_auth_denied_total(&self) -> u64 {
        self.rpc_auth_denied_total.load(Ordering::Relaxed)
    }

    /// Number of active scoped `tg_...` sub-tokens currently registered.
    #[inline]
    pub fn num_scoped_tokens(&self) -> usize {
        self.tokens.load().len()
    }

    fn extract_bearer_from_request<T>(req: &Request<T>) -> Option<&str> {
        if let Some(val) = req.metadata().get("authorization")
            && let Ok(raw) = val.to_str()
        {
            let tok = raw
                .strip_prefix("Bearer ")
                .or_else(|| raw.strip_prefix("bearer "))
                .unwrap_or(raw)
                .trim();
            if !tok.is_empty() {
                return Some(tok);
            }
        }
        None
    }

    fn deny_unauth(&self, msg: &'static str) -> Status {
        self.rpc_auth_denied_total.fetch_add(1, Ordering::Relaxed);
        Status::unauthenticated(msg)
    }

    fn deny_perm(&self, msg: impl Into<String>) -> Status {
        self.rpc_auth_denied_total.fetch_add(1, Ordering::Relaxed);
        Status::permission_denied(msg.into())
    }

    /// Authenticate a client/business RPC request without targeting a specific space yet
    /// (e.g. `Ping`, `ListSpaces`, `ListFlights`, or `TokenManage` endpoints).
    pub fn authenticate_business<T>(
        &self,
        req: &Request<T>,
        required: ApiPermissions,
    ) -> std::result::Result<VerifiedPrincipal, Status> {
        self.rpc_requests_total.fetch_add(1, Ordering::Relaxed);

        if !self.is_auth_enabled() {
            return Ok(VerifiedPrincipal {
                principal_id: "open".to_string(),
                perms: ApiPermissions::ROLE_MASTER,
                scope: None,
            });
        }

        let Some(provided) = Self::extract_bearer_from_request(req) else {
            return Err(self.deny_unauth("missing Authorization: Bearer <token> header"));
        };
        let provided_digest = sha256_bytes(provided);

        // 1. Check Master Token (`TIDEGRAPH_TOKEN`) in constant time:
        if let Some(ref master) = self.master_sha256
            && bool::from(provided_digest.ct_eq(master))
        {
            return Ok(VerifiedPrincipal {
                principal_id: "master".to_string(),
                perms: ApiPermissions::ROLE_MASTER,
                scope: None,
            });
        }

        // 2. Explicitly reject cluster `Join Token` on business/admin endpoints:
        if let Some(ref join) = self.join_sha256
            && bool::from(provided_digest.ct_eq(join))
        {
            return Err(self.deny_perm(
                "cluster TIDEGRAPH_JOIN_TOKEN is restricted to worker DoExchange and cannot access business or admin APIs",
            ));
        }

        // 3. Check optional static `TIDEGRAPH_READONLY_TOKEN` in constant time:
        if let Some(ref ro) = self.readonly_sha256
            && bool::from(provided_digest.ct_eq(ro))
        {
            let principal = VerifiedPrincipal {
                principal_id: "static_readonly".to_string(),
                perms: ApiPermissions::ROLE_READ,
                scope: None,
            };
            if !principal.has_permission(required) {
                return Err(self.deny_perm(
                    "read-only token does not have permission for this write or administrative operation",
                ));
            }
            return Ok(principal);
        }

        // 4. Check structured dynamic scoped token (`tg_<8hex_id>_<32hex_secret>`) in O(1) lock-free:
        if let Some(rest) = provided.strip_prefix(BUSINESS_TOKEN_PREFIX)
            && let Some((key_id, raw_secret)) = rest.split_once('_')
            && !key_id.is_empty()
            && !raw_secret.is_empty()
        {
            let table = self.tokens.load();
            if let Some(entry) = table.get(key_id) {
                let secret_digest = sha256_bytes(raw_secret);
                if bool::from(secret_digest.ct_eq(&entry.secret_sha256)) {
                    if let Some(exp_ms) = entry.meta.expires_at_ms
                        && now_epoch_ms() >= exp_ms
                    {
                        return Err(self.deny_unauth("API token has expired"));
                    }
                    if !entry.perms.contains(required) {
                        return Err(self.deny_perm(format!(
                            "token 'tg_{}' (role '{}') lacks required permission for this operation",
                            entry.meta.id, entry.meta.role
                        )));
                    }
                    return Ok(VerifiedPrincipal {
                        principal_id: format!("tg_{}", entry.meta.id),
                        perms: entry.perms,
                        scope: Some(entry.scope.clone()),
                    });
                }
            }
        }

        Err(self.deny_unauth("invalid or revoked TideGraph API token"))
    }

    /// Authenticate AND authorize an operation targeting a specific `space_id`.
    pub fn authorize_space<T>(
        &self,
        req: &Request<T>,
        required: ApiPermissions,
        space_id: &str,
    ) -> std::result::Result<VerifiedPrincipal, Status> {
        let principal = self.authenticate_business(req, required)?;
        let sid = space_id.trim();
        if !sid.is_empty() && !principal.allows_space(sid) {
            return Err(self.deny_perm(format!(
                "principal '{}' is not authorized to access space '{}'",
                principal.principal_id, sid
            )));
        }
        Ok(principal)
    }

    /// Authenticate inter-worker cluster communication (`FlightService::do_exchange`).
    ///
    /// - Rejects scoped business `tg_...` tokens and `readonly_token`.
    /// - Requires `TIDEGRAPH_JOIN_TOKEN` when configured (or when `strict_separate_join_token` is enabled).
    pub fn authorize_worker_exchange<T>(
        &self,
        req: &Request<T>,
    ) -> std::result::Result<(), Status> {
        self.rpc_requests_total.fetch_add(1, Ordering::Relaxed);

        if !self.is_auth_enabled() {
            return Ok(());
        }

        let Some(ref expected_join) = self.join_sha256 else {
            return Err(self.deny_perm(
                "cluster worker DoExchange is disabled because TIDEGRAPH_JOIN_TOKEN (--join-token) is not configured",
            ));
        };

        let Some(provided) = Self::extract_bearer_from_request(req) else {
            return Err(self.deny_unauth("missing cluster TIDEGRAPH_JOIN_TOKEN bearer header"));
        };
        if provided.starts_with(BUSINESS_TOKEN_PREFIX) {
            return Err(self.deny_perm(
                "business API token (tg_...) cannot access internal cluster worker DoExchange",
            ));
        }
        let digest = sha256_bytes(provided);
        if bool::from(digest.ct_eq(expected_join)) {
            return Ok(());
        }
        Err(self.deny_unauth("invalid cluster TIDEGRAPH_JOIN_TOKEN"))
    }

    /// Authenticate health/capability `DoAction("ping")` (accepts either valid business token or worker `join_token`).
    pub fn authorize_ping<T>(
        &self,
        req: &Request<T>,
    ) -> std::result::Result<Option<VerifiedPrincipal>, Status> {
        if !self.is_auth_enabled() {
            self.rpc_requests_total.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(VerifiedPrincipal {
                principal_id: "open".to_string(),
                perms: ApiPermissions::ROLE_MASTER,
                scope: None,
            }));
        }
        if let Some(provided) = Self::extract_bearer_from_request(req)
            && let Some(ref join) = self.join_sha256
            && bool::from(sha256_bytes(provided).ct_eq(join))
        {
            self.rpc_requests_total.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        self.authenticate_business(req, ApiPermissions::READ)
            .map(Some)
    }

    /// Mint a new scoped `tg_<8hex_id>_<32hex_secret>` API token, persist its SHA-256 hash to `redb`
    /// (when configured), and atomically publish it to the lock-free `ArcSwap` verification table.
    pub fn create_scoped_token(
        &self,
        name: &str,
        role: &str,
        space_patterns: &[String],
        ttl_sec: Option<u64>,
    ) -> Result<IssuedApiToken> {
        let (canonical_role, perms) = ApiPermissions::parse_role(role)?;
        let norm_patterns = normalize_space_patterns(space_patterns)?;
        let scope = CompiledSpaceScope::compile(&norm_patterns)?;

        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| Error::Internal("AuthManager write_lock poisoned".into()))?;

        let cur = self.tokens.load();
        let mut key_id = random_hex(4)?;
        while cur.contains_key(&key_id) {
            key_id = random_hex(4)?;
        }

        let raw_secret = Zeroizing::new(random_hex(16)?);
        let secret_sha256 = sha256_bytes(raw_secret.as_str());
        let secret_sha256_hex = hex_encode(&secret_sha256);

        let now_ms = now_epoch_ms();
        let expires_at_ms = ttl_sec
            .filter(|&s| s > 0)
            .map(|s| now_ms.saturating_add((s as i64).saturating_mul(1_000)));
        let preview = format!("{}{}_••••", BUSINESS_TOKEN_PREFIX, key_id);
        let raw_token = format!(
            "{}{}_{}",
            BUSINESS_TOKEN_PREFIX,
            key_id,
            raw_secret.as_str()
        );

        let record = StoredApiToken {
            id: key_id.clone(),
            name: name.trim().to_string(),
            secret_sha256_hex,
            token_preview: preview,
            role: canonical_role.to_string(),
            space_patterns: norm_patterns,
            created_at_ms: now_ms,
            expires_at_ms,
        };

        if let Some(ref store) = self.meta_store {
            store.save_api_token(&record)?;
        }

        let mut next_map = (**cur).clone();
        next_map.insert(
            key_id,
            CompiledTokenEntry {
                meta: record.clone(),
                secret_sha256,
                perms,
                scope,
            },
        );
        self.tokens.store(Arc::new(next_map));

        Ok(IssuedApiToken { raw_token, record })
    }

    /// List all registered scoped API tokens sorted by `created_at_ms` ascending (never returns secrets).
    pub fn list_scoped_tokens(&self) -> Vec<StoredApiToken> {
        let cur = self.tokens.load();
        let mut list: Vec<StoredApiToken> = cur.values().map(|e| e.meta.clone()).collect();
        list.sort_by(|a, b| {
            a.created_at_ms
                .cmp(&b.created_at_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        list
    }

    /// Immediately revoke a scoped API token by its 8-hex ID (accepts either `"a81f02c9"` or `"tg_a81f02c9"`).
    pub fn revoke_scoped_token(&self, token_id_or_prefix: &str) -> Result<bool> {
        let trimmed = token_id_or_prefix.trim();
        let clean_id = trimmed
            .strip_prefix(BUSINESS_TOKEN_PREFIX)
            .unwrap_or(trimmed);
        let clean_id = clean_id
            .split_once('_')
            .map_or(clean_id, |(id_part, _)| id_part)
            .trim();
        if clean_id.is_empty() {
            return Ok(false);
        }

        let _guard = self
            .write_lock
            .lock()
            .map_err(|_| Error::Internal("AuthManager write_lock poisoned".into()))?;

        if let Some(ref store) = self.meta_store {
            let _ = store.delete_api_token(clean_id)?;
        }

        let cur = self.tokens.load();
        if !cur.contains_key(clean_id) {
            return Ok(false);
        }
        let mut next_map = (**cur).clone();
        let existed = next_map.remove(clean_id).is_some();
        self.tokens.store(Arc::new(next_map));
        Ok(existed)
    }

    /// Enforce that a local file read/write path supplied over RPC stays strictly inside
    /// `self.data_sandbox_dir` (when configured) and contains no `..` traversal segments.
    pub fn validate_local_path(
        &self,
        raw_path: &str,
        for_write: bool,
    ) -> std::result::Result<PathBuf, Status> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Err(Status::invalid_argument("file path must not be empty"));
        }
        if trimmed.contains('\0') {
            return Err(Status::invalid_argument("file path contains NUL byte"));
        }
        let candidate = Path::new(trimmed);
        for comp in candidate.components() {
            if matches!(comp, Component::ParentDir) {
                self.rpc_auth_denied_total.fetch_add(1, Ordering::Relaxed);
                return Err(Status::permission_denied(format!(
                    "parent-directory traversal ('..') is forbidden in RPC path '{}'",
                    trimmed
                )));
            }
        }

        let Some(ref sandbox_root) = self.data_sandbox_dir else {
            return Ok(candidate.to_path_buf());
        };

        let _ = std::fs::create_dir_all(sandbox_root);
        let canon_root = sandbox_root
            .canonicalize()
            .unwrap_or_else(|_| sandbox_root.clone());

        let joined = if candidate.is_relative() {
            canon_root.join(candidate)
        } else {
            candidate.to_path_buf()
        };

        let check_target = if for_write {
            let parent = joined.parent().unwrap_or(&canon_root);
            if parent.exists() {
                parent
                    .canonicalize()
                    .map(|p| {
                        if let Some(fname) = joined.file_name() {
                            p.join(fname)
                        } else {
                            p
                        }
                    })
                    .unwrap_or(joined)
            } else {
                joined
            }
        } else if joined.exists() {
            joined.canonicalize().unwrap_or(joined)
        } else {
            joined
        };

        if !check_target.starts_with(&canon_root) {
            self.rpc_auth_denied_total.fetch_add(1, Ordering::Relaxed);
            return Err(Status::permission_denied(format!(
                "RPC path '{}' escapes configured --data-dir sandbox '{}'",
                trimmed,
                sandbox_root.display()
            )));
        }
        Ok(check_target)
    }

    /// Guard remote URIs / DSNs against cloud instance metadata SSRF (`169.254.169.254`, `fd00:ec2::254`, `metadata.google.internal`).
    pub fn validate_remote_target(&self, uri_or_dsn: &str) -> std::result::Result<(), Status> {
        if !self.block_ssrf_metadata {
            return Ok(());
        }
        let lower = uri_or_dsn.to_ascii_lowercase();
        for forbidden in [
            "169.254.169.254",
            "169.254.170.2",
            "fd00:ec2::254",
            "metadata.google.internal",
            "100.100.100.200",
        ] {
            if lower.contains(forbidden) {
                self.rpc_auth_denied_total.fetch_add(1, Ordering::Relaxed);
                return Err(Status::permission_denied(format!(
                    "remote target references blocked cloud metadata endpoint '{}'",
                    forbidden
                )));
            }
        }
        Ok(())
    }
}

/// True when `listen_addr` (`host:port`) binds strictly to a loopback interface (`127.0.0.1`, `[::1]`, or `localhost`).
pub fn is_loopback_listen_addr(listen_addr: &str) -> bool {
    let trimmed = listen_addr.trim();
    if let Ok(sock) = trimmed.parse::<std::net::SocketAddr>() {
        return sock.ip().is_loopback();
    }
    if let Some((host, _)) = trimmed.rsplit_once(':') {
        let h = host.trim_matches(|c| c == '[' || c == ']');
        if h.eq_ignore_ascii_case("localhost") {
            return true;
        }
        if let Ok(ip) = h.parse::<IpAddr>() {
            return ip.is_loopback();
        }
    }
    false
}

/// Parse a human-friendly byte size string such as `"4GB"`, `"512MB"`, `"2GiB"`, or raw bytes `"4294967296"`.
pub fn parse_byte_budget(raw: &str) -> Result<usize> {
    let s = raw.trim();
    if s.is_empty() || s == "0" {
        return Ok(0);
    }
    let upper = s.to_ascii_uppercase();
    let (num_part, mult): (&str, u64) = if let Some(n) = upper.strip_suffix("GIB") {
        (n, 1024 * 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix("GB") {
        (n, 1000 * 1000 * 1000)
    } else if let Some(n) = upper.strip_suffix('G') {
        (n, 1024 * 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix("MIB") {
        (n, 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix("MB") {
        (n, 1000 * 1000)
    } else if let Some(n) = upper.strip_suffix('M') {
        (n, 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix("KIB") {
        (n, 1024)
    } else if let Some(n) = upper.strip_suffix("KB") {
        (n, 1000)
    } else if let Some(n) = upper.strip_suffix('K') {
        (n, 1024)
    } else if let Some(n) = upper.strip_suffix('B') {
        (n, 1)
    } else {
        (upper.as_str(), 1)
    };
    let val: f64 = num_part
        .trim()
        .parse()
        .map_err(|e| Error::InvalidArgument(format!("invalid byte budget '{}': {}", raw, e)))?;
    if !val.is_finite() || val < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "byte budget '{}' must be a non-negative finite number",
            raw
        )));
    }
    Ok((val * (mult as f64)) as usize)
}
