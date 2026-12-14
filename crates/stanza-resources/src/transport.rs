//! Blocking HTTP resource transport adapter, proxy configuration, Hugging Face Hub URL
//! inspection, and offline mock testing boundary.
//!
//! All `ureq` concrete types and errors are isolated inside this module and mapped to
//! [`StanzaError::Network`] (`E203`), [`StanzaError::Config`] (`E005`), or [`StanzaError::Io`]
//! (`E001`).

// DD:DQ-4 — Enforces pure safe Rust without unsafe blocks.
// DD:DQ-60 — Implements a blocking synchronous transport without pulling in an async runtime.
// DD:DQ-61 — Isolates ureq (rustls + socks-proxy, no OpenSSL) behind an internal adapter module.
// DD:DQ-64 — Defines the Send + Sync ResourceTransport trait and project-owned TransferRequest/Response.
// DD:DQ-65 — Provides HttpTransport, ProxyConfig, TransportConfig, 128 KiB streaming, timeouts, and retry classification.
// DD:DQ-66 — Parses Hugging Face resolve URLs using std only and prevents cross-domain Authorization leakage.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::constants::CRATE_VERSION;
use stanza_resf_infra::error::{Result, StanzaError};
use ureq::config::RedirectAuthHeaders;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
use ureq::{Agent, Proxy, ResponseExt};

use crate::checksum::STREAM_BUFFER_SIZE;

/// Default connection timeout for remote resource transfers (30 seconds).
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Default read timeout for remote resource transfers (120 seconds).
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(120);

/// Default maximum HTTP redirect hops followed per request.
pub const DEFAULT_MAX_REDIRECTS: u32 = 10;

/// Default maximum retry attempts for transient network failures.
pub const DEFAULT_MAX_RETRIES: usize = 2;

/// Primary environment variable supplying a Hugging Face Hub bearer token.
pub const ENV_HF_TOKEN: &str = "HF_TOKEN";

/// Fallback environment variable supplying a Hugging Face Hub bearer token.
pub const ENV_HUGGING_FACE_HUB_TOKEN: &str = "HUGGING_FACE_HUB_TOKEN";

/// Canonical hostname eligible to receive Hugging Face bearer authorization headers.
pub const HUGGING_FACE_HOST: &str = "huggingface.co";

/// Parsed components of a Hugging Face Hub `/resolve/` artifact URL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HfResolveTarget {
    repo_id: String,
    revision: String,
    filename: String,
}

impl HfResolveTarget {
    /// Returns the `<org>/<repo>` repository identifier.
    pub fn repo_id(&self) -> &str {
        &self.repo_id
    }

    /// Returns the git revision or tag segment (for example `"v1.15.0"` or `"main"`).
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// Returns the relative artifact path inside the repository.
    pub fn filename(&self) -> &str {
        &self.filename
    }
}

/// Parses a Hugging Face Hub artifact URL of the form
/// `https://huggingface.co/{org}/{repo}/resolve/{revision}/{filename}` using `std` string
/// splitting only (no external regex dependency).
pub fn parse_hf_resolve_url(url: &str) -> Option<HfResolveTarget> {
    let rest = url.strip_prefix("https://huggingface.co/")?;
    if rest.is_empty() || rest.bytes().any(|b| b.is_ascii_control() || b == b' ') {
        return None;
    }

    let mut parts = rest.splitn(5, '/');
    let org = parts.next()?;
    let repo = parts.next()?;
    let resolve_kw = parts.next()?;
    let revision = parts.next()?;
    let filename = parts.next()?;

    if org.is_empty()
        || repo.is_empty()
        || resolve_kw != "resolve"
        || revision.is_empty()
        || filename.is_empty()
        || filename.starts_with('/')
    {
        return None;
    }

    Some(HfResolveTarget {
        repo_id: format!("{org}/{repo}"),
        revision: revision.to_owned(),
        filename: filename.to_owned(),
    })
}

/// Project-owned HTTP transfer request consumed by [`ResourceTransport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TransferRequest {
    url: String,
    headers: BTreeMap<String, String>,
    allow_hf_auth: bool,
}

impl TransferRequest {
    /// Creates a GET transfer request targeting `url` with `allow_hf_auth = true`.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            headers: BTreeMap::new(),
            allow_hf_auth: true,
        }
    }

    /// Attaches or replaces an HTTP header on this request.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Controls whether configured Hugging Face bearer authentication may be attached when
    /// targeting `https://huggingface.co`.
    pub const fn with_allow_hf_auth(mut self, allow_hf_auth: bool) -> Self {
        self.allow_hf_auth = allow_hf_auth;
        self
    }

    /// Returns the target URL.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Returns the ordered map of caller-supplied headers.
    pub fn headers(&self) -> &BTreeMap<String, String> {
        &self.headers
    }

    /// Returns whether Hugging Face Hub bearer auth is permitted for this request.
    pub const fn allow_hf_auth(&self) -> bool {
        self.allow_hf_auth
    }
}

/// Project-owned HTTP transfer response metadata returned by [`ResourceTransport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TransferResponse {
    final_url: String,
    status: u16,
    bytes_written: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content_length: Option<u64>,
}

impl TransferResponse {
    /// Constructs a [`TransferResponse`] (useful both for adapters and offline mock transports).
    pub fn new(
        final_url: impl Into<String>,
        status: u16,
        bytes_written: u64,
        content_length: Option<u64>,
    ) -> Self {
        Self {
            final_url: final_url.into(),
            status,
            bytes_written,
            content_length,
        }
    }

    /// Returns the final URL after any HTTP redirects.
    pub fn final_url(&self) -> &str {
        &self.final_url
    }

    /// Returns the HTTP status code of the final response.
    pub const fn status(&self) -> u16 {
        self.status
    }

    /// Returns the total number of body bytes written to the destination writer.
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Returns the declared `Content-Length` header value, if present.
    pub const fn content_length(&self) -> Option<u64> {
        self.content_length
    }
}

/// Synchronous, thread-safe resource transfer abstraction isolating external HTTP clients.
pub trait ResourceTransport: Send + Sync {
    /// Streams the response body for `request` directly into `writer`.
    ///
    /// # Errors
    ///
    /// - Returns [`StanzaError::Network`] (`E203`) for transport failures, timeouts, invalid URLs,
    ///   non-2xx HTTP status codes, or `Content-Length` truncation mismatches.
    /// - Returns [`StanzaError::Io`] (`E001`) if writing to `writer` fails.
    fn fetch_to_writer(
        &self,
        request: &TransferRequest,
        writer: &mut dyn Write,
    ) -> Result<TransferResponse>;

    /// Fetches the response body for `request` into an in-memory byte vector.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::fetch_to_writer`].
    fn fetch_bytes(&self, request: &TransferRequest) -> Result<(Vec<u8>, TransferResponse)> {
        let mut bytes = Vec::new();
        let response = self.fetch_to_writer(request, &mut bytes)?;
        Ok((bytes, response))
    }
}

/// Explicit and environment-backed HTTP/HTTPS/SOCKS proxy configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProxyConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    http: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    https: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    all: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    no_proxy: Vec<String>,
    use_env_proxies: bool,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ProxyConfig {
    /// Creates a proxy configuration with no explicit overrides and `use_env_proxies = true`.
    pub const fn new() -> Self {
        Self {
            http: None,
            https: None,
            all: None,
            no_proxy: Vec::new(),
            use_env_proxies: true,
        }
    }

    /// Sets the explicit proxy URI used for `http://` targets.
    pub fn with_http(mut self, proxy_uri: impl Into<String>) -> Self {
        self.http = Some(proxy_uri.into());
        self
    }

    /// Sets the explicit proxy URI used for `https://` targets.
    pub fn with_https(mut self, proxy_uri: impl Into<String>) -> Self {
        self.https = Some(proxy_uri.into());
        self
    }

    /// Sets a fallback proxy URI used for both `http://` and `https://` targets.
    pub fn with_all(mut self, proxy_uri: impl Into<String>) -> Self {
        self.all = Some(proxy_uri.into());
        self
    }

    /// Sets explicit host bypass patterns (equivalent to `NO_PROXY`).
    pub fn with_no_proxy<I, S>(mut self, patterns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.no_proxy = patterns.into_iter().map(Into::into).collect();
        self
    }

    /// Controls whether standard proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`,
    /// `ALL_PROXY`, `NO_PROXY`) are consulted when explicit overrides are not set.
    pub const fn with_use_env_proxies(mut self, use_env_proxies: bool) -> Self {
        self.use_env_proxies = use_env_proxies;
        self
    }

    /// Returns the explicit `http://` proxy URI, if configured.
    pub fn http(&self) -> Option<&str> {
        self.http.as_deref()
    }

    /// Returns the explicit `https://` proxy URI, if configured.
    pub fn https(&self) -> Option<&str> {
        self.https.as_deref()
    }

    /// Returns the explicit catch-all proxy URI, if configured.
    pub fn all(&self) -> Option<&str> {
        self.all.as_deref()
    }

    /// Returns the explicit `no_proxy` bypass patterns.
    pub fn no_proxy(&self) -> &[String] {
        &self.no_proxy
    }

    /// Returns whether proxy environment variables are enabled.
    pub const fn use_env_proxies(&self) -> bool {
        self.use_env_proxies
    }

    /// Validates all explicitly configured proxy URIs.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if any explicit proxy URI is empty or malformed.
    pub fn validate(&self) -> Result<()> {
        if let Some(uri) = &self.http {
            parse_proxy_uri("http", uri)?;
        }
        if let Some(uri) = &self.https {
            parse_proxy_uri("https", uri)?;
        }
        if let Some(uri) = &self.all {
            parse_proxy_uri("all", uri)?;
        }
        Ok(())
    }

    // DD:DQ-73 — Routes per-scheme and no_proxy rules in transport.rs before binding a single ureq::Proxy.
    /// Purely resolves the effective proxy URI for `target_url` using `get_env` for environment
    /// lookups.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if the resolved proxy URI is malformed.
    pub fn resolve_proxy_uri_with_env<F>(
        &self,
        target_url: &str,
        get_env: F,
    ) -> Result<Option<String>>
    where
        F: Fn(&str) -> Option<String>,
    {
        let Some((scheme, host)) = extract_scheme_and_host(target_url) else {
            return Ok(None);
        };

        if self.matches_no_proxy(&host, &get_env) {
            return Ok(None);
        }

        let explicit = match scheme.as_str() {
            "https" => self.https.as_deref().or(self.all.as_deref()),
            "http" => self.http.as_deref().or(self.all.as_deref()),
            _ => self.all.as_deref(),
        };

        if let Some(uri) = explicit {
            let trimmed = uri.trim();
            parse_proxy_uri(&scheme, trimmed)?;
            return Ok(Some(trimmed.to_owned()));
        }

        if !self.use_env_proxies {
            return Ok(None);
        }

        let env_keys: &[&str] = match scheme.as_str() {
            "https" => &["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"],
            "http" => &["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"],
            _ => &["ALL_PROXY", "all_proxy"],
        };

        for key in env_keys {
            if let Some(val) = get_env(key) {
                let trimmed = val.trim();
                if trimmed.is_empty() {
                    continue;
                }
                parse_proxy_uri(key, trimmed)?;
                return Ok(Some(trimmed.to_owned()));
            }
        }

        Ok(None)
    }

    fn matches_no_proxy<F>(&self, host: &str, get_env: &F) -> bool
    where
        F: Fn(&str) -> Option<String>,
    {
        let host_lower = host.to_ascii_lowercase();
        for pattern in &self.no_proxy {
            if no_proxy_pattern_matches(pattern, &host_lower) {
                return true;
            }
        }

        if self.use_env_proxies {
            for key in ["NO_PROXY", "no_proxy"] {
                if let Some(raw) = get_env(key) {
                    for pattern in raw.split(',') {
                        if no_proxy_pattern_matches(pattern, &host_lower) {
                            return true;
                        }
                    }
                    break;
                }
            }
        }

        false
    }
}

/// Configuration for [`HttpTransport`] covering timeouts, redirects, retries, proxy routing,
/// User-Agent, and Hugging Face Hub bearer token resolution.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TransportConfig {
    connect_timeout: Duration,
    read_timeout: Duration,
    max_redirects: u32,
    max_retries: usize,
    user_agent: String,
    proxy: ProxyConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hf_token: Option<String>,
    use_env_hf_token: bool,
}

impl fmt::Debug for TransportConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransportConfig")
            .field("connect_timeout", &self.connect_timeout)
            .field("read_timeout", &self.read_timeout)
            .field("max_redirects", &self.max_redirects)
            .field("max_retries", &self.max_retries)
            .field("user_agent", &self.user_agent)
            .field("proxy", &self.proxy)
            .field("hf_token", &self.hf_token.as_ref().map(|_| "<redacted>"))
            .field("use_env_hf_token", &self.use_env_hf_token)
            .finish()
    }
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl TransportConfig {
    /// Creates a [`TransportConfig`] with default timeouts (`connect = 30s`, `read = 120s`),
    /// `max_redirects = 10`, `max_retries = 2`, `User-Agent = stanza-resf/<CRATE_VERSION>`,
    /// environment proxy support enabled, and environment `HF_TOKEN` fallback enabled.
    pub fn new() -> Self {
        // DD:DQ-261 — Aligns the default HTTP User-Agent to stanza-resf/<CRATE_VERSION>.
        Self {
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            read_timeout: DEFAULT_READ_TIMEOUT,
            max_redirects: DEFAULT_MAX_REDIRECTS,
            max_retries: DEFAULT_MAX_RETRIES,
            user_agent: format!("stanza-resf/{CRATE_VERSION}"),
            proxy: ProxyConfig::new(),
            hf_token: None,
            use_env_hf_token: true,
        }
    }

    /// Sets the TCP/TLS connection timeout.
    pub const fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Sets the response-header and per-read timeout.
    pub const fn with_read_timeout(mut self, timeout: Duration) -> Self {
        self.read_timeout = timeout;
        self
    }

    /// Sets the maximum number of HTTP redirects followed per request.
    pub const fn with_max_redirects(mut self, max_redirects: u32) -> Self {
        self.max_redirects = max_redirects;
        self
    }

    /// Sets the maximum number of retries attempted for transient network failures.
    pub const fn with_max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Sets the `User-Agent` header value sent on outgoing requests.
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = user_agent.into();
        self
    }

    /// Sets the [`ProxyConfig`] applied to outgoing requests.
    pub fn with_proxy(mut self, proxy: ProxyConfig) -> Self {
        self.proxy = proxy;
        self
    }

    /// Explicitly configures a Hugging Face Hub bearer token.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `token` is empty, whitespace-only, or contains
    /// ASCII control characters.
    pub fn with_hf_token(mut self, token: impl Into<String>) -> Result<Self> {
        let raw = token.into();
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_control()) {
            return Err(StanzaError::config(
                "Hugging Face token must be non-empty and must not contain control characters",
            ));
        }
        self.hf_token = Some(trimmed.to_owned());
        Ok(self)
    }

    /// Controls whether `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` environment variables are
    /// consulted when no explicit token is set.
    pub const fn with_use_env_hf_token(mut self, use_env_hf_token: bool) -> Self {
        self.use_env_hf_token = use_env_hf_token;
        self
    }

    /// Returns the configured connection timeout.
    pub const fn connect_timeout(&self) -> Duration {
        self.connect_timeout
    }

    /// Returns the configured read timeout.
    pub const fn read_timeout(&self) -> Duration {
        self.read_timeout
    }

    /// Returns the maximum redirect hops allowed.
    pub const fn max_redirects(&self) -> u32 {
        self.max_redirects
    }

    /// Returns the maximum retry count for transient failures.
    pub const fn max_retries(&self) -> usize {
        self.max_retries
    }

    /// Returns the configured `User-Agent` header string.
    pub fn user_agent(&self) -> &str {
        &self.user_agent
    }

    /// Returns the configured [`ProxyConfig`].
    pub const fn proxy(&self) -> &ProxyConfig {
        &self.proxy
    }

    /// Returns whether an explicit Hugging Face token has been configured.
    pub const fn has_explicit_hf_token(&self) -> bool {
        self.hf_token.is_some()
    }

    /// Returns whether environment variable fallback for Hugging Face tokens is enabled.
    pub const fn use_env_hf_token(&self) -> bool {
        self.use_env_hf_token
    }

    /// Validates all fields of this [`TransportConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) on zero timeouts, empty/invalid User-Agent,
    /// invalid explicit token, or invalid proxy URIs.
    pub fn validate(&self) -> Result<()> {
        if self.connect_timeout.is_zero() {
            return Err(StanzaError::config(
                "transport connect_timeout must be greater than zero",
            ));
        }
        if self.read_timeout.is_zero() {
            return Err(StanzaError::config(
                "transport read_timeout must be greater than zero",
            ));
        }
        if self.user_agent.trim().is_empty()
            || self.user_agent.bytes().any(|b| b.is_ascii_control())
        {
            return Err(StanzaError::config(
                "transport user_agent must be non-empty without control characters",
            ));
        }
        if let Some(tok) = &self.hf_token {
            let trimmed = tok.trim();
            if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_control()) {
                return Err(StanzaError::config(
                    "Hugging Face token must be non-empty without control characters",
                ));
            }
        }
        self.proxy.validate()
    }

    /// Purely resolves the effective Hugging Face Hub token using `get_env` for environment
    /// fallback (`HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`).
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if an explicit or environment token contains
    /// control characters or an explicit token is empty.
    pub fn resolve_hf_token_with_env<F>(&self, get_env: F) -> Result<Option<String>>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(tok) = &self.hf_token {
            let trimmed = tok.trim();
            if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_control()) {
                return Err(StanzaError::config(
                    "explicit Hugging Face token must be non-empty without control characters",
                ));
            }
            return Ok(Some(trimmed.to_owned()));
        }

        if !self.use_env_hf_token {
            return Ok(None);
        }

        for key in [ENV_HF_TOKEN, ENV_HUGGING_FACE_HUB_TOKEN] {
            if let Some(raw) = get_env(key) {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.bytes().any(|b| b.is_ascii_control()) {
                    return Err(StanzaError::config(format!(
                        "environment variable '{key}' contains control characters"
                    )));
                }
                return Ok(Some(trimmed.to_owned()));
            }
        }

        Ok(None)
    }

    /// Resolves the effective Hugging Face Hub token from explicit configuration or the process
    /// environment.
    ///
    /// # Errors
    ///
    /// Propagates [`StanzaError::Config`] (`E005`) from [`Self::resolve_hf_token_with_env`].
    pub fn resolve_hf_token(&self) -> Result<Option<String>> {
        self.resolve_hf_token_with_env(|key| std::env::var(key).ok())
    }
}

/// Default blocking HTTP/HTTPS [`ResourceTransport`] backed by `ureq` with pure-Rust `rustls`.
#[derive(Clone)]
pub struct HttpTransport {
    agent: Agent,
    config: TransportConfig,
    resolved_hf_token: Option<String>,
}

impl fmt::Debug for HttpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpTransport")
            .field("config", &self.config)
            .field("has_hf_token", &self.resolved_hf_token.is_some())
            .finish()
    }
}

impl HttpTransport {
    /// Creates an [`HttpTransport`] from `config`, reading optional environment variables from the
    /// process environment.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `config` fails validation.
    pub fn new(config: TransportConfig) -> Result<Self> {
        Self::new_with_env(config, |key| std::env::var(key).ok())
    }

    /// Creates an [`HttpTransport`] using default [`TransportConfig`] settings.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if environment token/proxy values are invalid.
    pub fn with_defaults() -> Result<Self> {
        Self::new(TransportConfig::default())
    }

    /// Creates an [`HttpTransport`] using a pure environment-lookup closure for deterministic
    /// testing without mutating process environment variables.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `config` or resolved token values are invalid.
    pub fn new_with_env<F>(config: TransportConfig, get_env: F) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        config.validate()?;
        let resolved_hf_token = config.resolve_hf_token_with_env(&get_env)?;

        let tls_config = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .root_certs(RootCerts::WebPki)
            .build();

        // DD:DQ-73 — Configures RedirectAuthHeaders::SameHost to block cross-domain and downgrade token leaks.
        let agent_config = Agent::config_builder()
            .tls_config(tls_config)
            .proxy(None)
            .timeout_connect(Some(config.connect_timeout))
            .timeout_per_read(Some(config.read_timeout))
            .timeout_recv_response(Some(config.read_timeout))
            .max_redirects(config.max_redirects)
            .redirect_auth_headers(RedirectAuthHeaders::SameHost)
            .user_agent(config.user_agent.as_str())
            .http_status_as_error(false)
            .build();

        Ok(Self {
            agent: agent_config.into(),
            config,
            resolved_hf_token,
        })
    }

    /// Returns the immutable [`TransportConfig`] used by this transport.
    pub const fn config(&self) -> &TransportConfig {
        &self.config
    }

    fn resolve_proxy_for_url(&self, url: &str) -> Result<Option<Proxy>> {
        let proxy_uri = self
            .config
            .proxy
            .resolve_proxy_uri_with_env(url, |key| std::env::var(key).ok())?;
        match proxy_uri {
            Some(uri) => {
                let parsed = parse_proxy_uri("resolved", &uri)?;
                Ok(Some(parsed))
            }
            None => Ok(None),
        }
    }
}

impl ResourceTransport for HttpTransport {
    fn fetch_to_writer(
        &self,
        request: &TransferRequest,
        writer: &mut dyn Write,
    ) -> Result<TransferResponse> {
        let target_url = request.url.trim();
        let Some((scheme, _host)) = extract_scheme_and_host(target_url) else {
            return Err(StanzaError::network(
                None,
                format!("invalid transfer URL '{target_url}': missing scheme or host"),
            ));
        };
        if scheme != "http" && scheme != "https" {
            return Err(StanzaError::network(
                None,
                format!("unsupported transfer URL scheme '{scheme}' in '{target_url}'"),
            ));
        }

        let proxy = self.resolve_proxy_for_url(target_url).map_err(|err| {
            StanzaError::network(
                None,
                format!("failed to resolve proxy for '{target_url}': {err}"),
            )
        })?;

        let mut req_builder = self.agent.get(target_url);
        if let Some(proxy) = proxy {
            req_builder = req_builder.config().proxy(Some(proxy)).build();
        }

        let mut has_explicit_auth = false;
        for (name, value) in &request.headers {
            if name.eq_ignore_ascii_case("authorization") {
                has_explicit_auth = true;
            }
            req_builder = req_builder.header(name.as_str(), value.as_str());
        }

        if !has_explicit_auth
            && request.allow_hf_auth
            && is_huggingface_https_url(target_url)
            && let Some(token) = &self.resolved_hf_token
        {
            req_builder = req_builder.header("Authorization", &format!("Bearer {token}"));
        }

        let mut response = req_builder
            .call()
            .map_err(|err| map_ureq_error(err, target_url))?;

        let status = response.status().as_u16();
        let final_url = response.get_uri().to_string();

        if !(200..300).contains(&status) {
            return Err(StanzaError::network(
                Some(status),
                format!("unexpected HTTP status {status} while fetching '{final_url}'"),
            ));
        }

        let content_length = response.body().content_length();
        let mut reader = response.body_mut().as_reader();
        let mut buf = vec![0u8; STREAM_BUFFER_SIZE];
        let mut bytes_written: u64 = 0;

        loop {
            let read = reader.read(&mut buf).map_err(|err| {
                StanzaError::network(
                    None,
                    format!("failed reading response body from '{final_url}': {err}"),
                )
            })?;
            if read == 0 {
                break;
            }
            writer
                .write_all(&buf[..read])
                .map_err(|err| StanzaError::io("write downloaded response stream", None, err))?;
            bytes_written = bytes_written.saturating_add(read as u64);
        }

        if let Some(expected_len) = content_length
            && bytes_written != expected_len
        {
            return Err(StanzaError::network(
                Some(status),
                format!(
                    "truncated response body from '{final_url}': expected {expected_len} bytes, received {bytes_written} bytes"
                ),
            ));
        }

        Ok(TransferResponse {
            final_url,
            status,
            bytes_written,
            content_length,
        })
    }
}

/// Returns `true` when `err` represents a transient network or HTTP error eligible for retry
/// (`HTTP 408/429/500/502/503/504`, timeouts, or connection-level transport interruptions).
pub fn is_retryable_network_error(err: &StanzaError) -> bool {
    match err {
        StanzaError::Network {
            status: Some(code), ..
        } => matches!(code, 408 | 429 | 500 | 502 | 503 | 504),
        StanzaError::Network {
            status: None,
            message,
        } => {
            let lower = message.to_ascii_lowercase();
            lower.contains("timeout")
                || lower.contains("timed out")
                || lower.contains("connection reset")
                || lower.contains("connection aborted")
                || lower.contains("broken pipe")
                || lower.contains("unexpected eof")
                || lower.contains("peer disconnected")
                || lower.contains("connection failed")
                || lower.contains("truncated")
        }
        _ => false,
    }
}

fn parse_proxy_uri(label: &str, uri: &str) -> Result<Proxy> {
    let trimmed = uri.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_control()) {
        return Err(StanzaError::config(format!(
            "invalid {label} proxy URI '{uri}': must be non-empty without control characters"
        )));
    }
    Proxy::new(trimmed)
        .map_err(|err| StanzaError::config(format!("invalid {label} proxy URI '{uri}': {err}")))
}

fn extract_scheme_and_host(url: &str) -> Option<(String, String)> {
    let (scheme_raw, rest) = url.split_once("://")?;
    if scheme_raw.is_empty()
        || !scheme_raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
    {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next()?;
    if authority.is_empty() {
        return None;
    }
    let host_port = authority.rsplit('@').next()?;
    if host_port.is_empty() {
        return None;
    }
    let host = if let Some(stripped) = host_port.strip_prefix('[') {
        let end = stripped.find(']')?;
        &stripped[..end]
    } else {
        host_port.split(':').next()?
    };
    if host.is_empty() {
        return None;
    }
    Some((scheme_raw.to_ascii_lowercase(), host.to_ascii_lowercase()))
}

fn is_huggingface_https_url(url: &str) -> bool {
    matches!(
        extract_scheme_and_host(url),
        Some((scheme, host)) if scheme == "https" && host == HUGGING_FACE_HOST
    )
}

fn no_proxy_pattern_matches(raw_pattern: &str, host_lower: &str) -> bool {
    let pattern = raw_pattern.trim().to_ascii_lowercase();
    if pattern.is_empty() {
        return false;
    }
    if pattern == "*" {
        return true;
    }

    // Strip optional :port suffix on non-IPv6 patterns.
    let pattern_host = if !pattern.starts_with('[') {
        pattern.split(':').next().unwrap_or(&pattern)
    } else {
        &pattern
    };

    if let Some(suffix) = pattern_host.strip_prefix("*.") {
        return !suffix.is_empty()
            && (host_lower == suffix || host_lower.ends_with(&format!(".{suffix}")));
    }
    if let Some(suffix) = pattern_host.strip_prefix('.') {
        return !suffix.is_empty()
            && (host_lower == suffix || host_lower.ends_with(&format!(".{suffix}")));
    }

    host_lower == pattern_host
}

fn map_ureq_error(err: ureq::Error, url: &str) -> StanzaError {
    match err {
        ureq::Error::StatusCode(code) => {
            StanzaError::network(Some(code), format!("HTTP status {code} for '{url}'"))
        }
        other => StanzaError::network(None, format!("HTTP transport error for '{url}': {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[test]
    fn transport_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<HfResolveTarget>();
        assert_send_sync::<TransferRequest>();
        assert_send_sync::<TransferResponse>();
        assert_send_sync::<ProxyConfig>();
        assert_send_sync::<TransportConfig>();
        assert_send_sync::<HttpTransport>();
    }

    #[test]
    fn parse_hf_resolve_url_matches_valid_and_rejects_invalid_urls() {
        let valid =
            "https://huggingface.co/stanfordnlp/stanza-en/resolve/v1.15.0/models/pos/ewt.pt";
        let target = parse_hf_resolve_url(valid).unwrap();
        assert_eq!(target.repo_id(), "stanfordnlp/stanza-en");
        assert_eq!(target.revision(), "v1.15.0");
        assert_eq!(target.filename(), "models/pos/ewt.pt");

        let default_zip =
            "https://huggingface.co/stanfordnlp/stanza-en/resolve/v1.15.0/models/default.zip";
        let target_zip = parse_hf_resolve_url(default_zip).unwrap();
        assert_eq!(target_zip.filename(), "models/default.zip");

        let invalids = [
            "http://huggingface.co/stanfordnlp/stanza-en/resolve/v1.15.0/models/default.zip",
            "https://example.com/stanfordnlp/stanza-en/resolve/v1.15.0/models/default.zip",
            "https://huggingface.co/stanfordnlp/stanza-en/blob/v1.15.0/models/default.zip",
            "https://huggingface.co/stanfordnlp/stanza-en/resolve/v1.15.0/",
            "https://huggingface.co/stanfordnlp/stanza-en/resolve//models/default.zip",
            "https://huggingface.co//stanza-en/resolve/v1.15.0/models/default.zip",
        ];
        for bad in invalids {
            assert!(parse_hf_resolve_url(bad).is_none(), "url={bad}");
        }
    }

    #[test]
    fn proxy_config_routes_by_scheme_no_proxy_and_validates_uris() {
        let cfg = ProxyConfig::new()
            .with_http("http://127.0.0.1:8080")
            .with_https("http://127.0.0.1:8443")
            .with_no_proxy(["localhost", ".internal.example"])
            .with_use_env_proxies(false);
        cfg.validate().unwrap();

        let no_env = |_: &str| -> Option<String> { None };
        assert_eq!(
            cfg.resolve_proxy_uri_with_env("http://example.org/a", no_env)
                .unwrap()
                .as_deref(),
            Some("http://127.0.0.1:8080")
        );
        assert_eq!(
            cfg.resolve_proxy_uri_with_env("https://huggingface.co/a", no_env)
                .unwrap()
                .as_deref(),
            Some("http://127.0.0.1:8443")
        );
        assert_eq!(
            cfg.resolve_proxy_uri_with_env("https://api.internal.example/a", no_env)
                .unwrap(),
            None
        );
        assert_eq!(
            cfg.resolve_proxy_uri_with_env("http://localhost:9000/a", no_env)
                .unwrap(),
            None
        );

        let env_cfg = ProxyConfig::new();
        let fake_env = |key: &str| -> Option<String> {
            match key {
                "HTTPS_PROXY" => Some("socks5://127.0.0.1:1080".to_owned()),
                "NO_PROXY" => Some("127.0.0.1,*.bypass.test".to_owned()),
                _ => None,
            }
        };
        assert_eq!(
            env_cfg
                .resolve_proxy_uri_with_env("https://huggingface.co/a", fake_env)
                .unwrap()
                .as_deref(),
            Some("socks5://127.0.0.1:1080")
        );
        assert_eq!(
            env_cfg
                .resolve_proxy_uri_with_env("https://sub.bypass.test/a", fake_env)
                .unwrap(),
            None
        );

        let bad_cfg = ProxyConfig::new().with_https("ftp://invalid-scheme:21");
        let err = bad_cfg.validate().unwrap_err();
        assert_eq!(err.code(), "E005");

        let empty_cfg = ProxyConfig::new().with_http("   ");
        assert_eq!(empty_cfg.validate().unwrap_err().code(), "E005");
    }

    #[test]
    fn transport_config_uses_stanza_resf_default_user_agent() {
        let cfg = TransportConfig::new();
        assert_eq!(cfg.user_agent(), format!("stanza-resf/{CRATE_VERSION}"));
        cfg.validate().unwrap();
    }

    #[test]
    fn transport_config_resolves_hf_token_with_precedence_and_redacts_debug() {
        let err = TransportConfig::new().with_hf_token("   ").unwrap_err();
        assert_eq!(err.code(), "E005");

        let explicit = TransportConfig::new()
            .with_hf_token("hf_secret_explicit")
            .unwrap();
        let debug_str = format!("{explicit:?}");
        assert!(!debug_str.contains("hf_secret_explicit"));
        assert!(debug_str.contains("<redacted>"));

        let env_both = |key: &str| -> Option<String> {
            match key {
                "HF_TOKEN" => Some("hf_from_primary".to_owned()),
                "HUGGING_FACE_HUB_TOKEN" => Some("hf_from_secondary".to_owned()),
                _ => None,
            }
        };
        assert_eq!(
            explicit
                .resolve_hf_token_with_env(env_both)
                .unwrap()
                .as_deref(),
            Some("hf_secret_explicit")
        );

        let default_cfg = TransportConfig::new();
        assert_eq!(
            default_cfg
                .resolve_hf_token_with_env(env_both)
                .unwrap()
                .as_deref(),
            Some("hf_from_primary")
        );

        let env_secondary = |key: &str| -> Option<String> {
            match key {
                "HF_TOKEN" => Some("   ".to_owned()),
                "HUGGING_FACE_HUB_TOKEN" => Some("hf_from_secondary".to_owned()),
                _ => None,
            }
        };
        assert_eq!(
            default_cfg
                .resolve_hf_token_with_env(env_secondary)
                .unwrap()
                .as_deref(),
            Some("hf_from_secondary")
        );

        let disabled = TransportConfig::new().with_use_env_hf_token(false);
        assert_eq!(disabled.resolve_hf_token_with_env(env_both).unwrap(), None);
    }

    #[test]
    fn retryable_error_classification_matches_contract() {
        for status in [408u16, 429, 500, 502, 503, 504] {
            assert!(is_retryable_network_error(&StanzaError::network(
                Some(status),
                "transient"
            )));
        }
        for status in [400u16, 401, 403, 404, 410] {
            assert!(!is_retryable_network_error(&StanzaError::network(
                Some(status),
                "permanent"
            )));
        }
        assert!(is_retryable_network_error(&StanzaError::network(
            None,
            "HTTP transport error: timeout"
        )));
        assert!(!is_retryable_network_error(&StanzaError::archive(
            "zip slip"
        )));
    }

    #[test]
    fn http_transport_streams_from_local_server_and_detects_truncation_and_404() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                }

                if req_line.starts_with("GET /ok ") {
                    let body = b"hello stanza streaming";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                    stream.write_all(body).unwrap();
                } else if req_line.starts_with("GET /truncated ") {
                    let resp =
                        "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort";
                    stream.write_all(resp.as_bytes()).unwrap();
                } else {
                    let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found";
                    stream.write_all(resp.as_bytes()).unwrap();
                }
            }
        });

        let cfg = TransportConfig::new()
            .with_proxy(ProxyConfig::new().with_use_env_proxies(false))
            .with_use_env_hf_token(false);
        let transport = HttpTransport::new_with_env(cfg, |_| None).unwrap();

        let (bytes, meta) = transport
            .fetch_bytes(&TransferRequest::new(format!("http://{addr}/ok")))
            .unwrap();
        assert_eq!(bytes, b"hello stanza streaming");
        assert_eq!(meta.status(), 200);
        assert_eq!(meta.bytes_written(), 22);
        assert_eq!(meta.content_length(), Some(22));

        let trunc_err = transport
            .fetch_bytes(&TransferRequest::new(format!("http://{addr}/truncated")))
            .unwrap_err();
        assert_eq!(trunc_err.code(), "E203");

        let not_found = transport
            .fetch_bytes(&TransferRequest::new(format!("http://{addr}/missing")))
            .unwrap_err();
        assert_eq!(not_found.code(), "E203");
        assert!(matches!(
            not_found,
            StanzaError::Network {
                status: Some(404),
                ..
            }
        ));

        server.join().unwrap();
    }

    #[test]
    fn http_transport_strips_authorization_header_on_cross_host_redirect() {
        let target_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let target_addr = target_listener.local_addr().unwrap();
        let origin_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin_addr = origin_listener.local_addr().unwrap();

        let observed_target_headers = Arc::new(Mutex::new(Vec::<String>::new()));
        let observed_clone = Arc::clone(&observed_target_headers);

        let target_server = thread::spawn(move || {
            let (mut stream, _) = target_listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut headers = Vec::new();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                headers.push(line.trim().to_ascii_lowercase());
            }
            observed_clone.lock().unwrap().extend(headers);
            let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let origin_server = thread::spawn(move || {
            let (mut stream, _) = origin_listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }
            // Redirect from 127.0.0.1 to localhost (different host string -> cross-host).
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://localhost:{}/final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                target_addr.port()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let cfg = TransportConfig::new()
            .with_proxy(ProxyConfig::new().with_use_env_proxies(false))
            .with_use_env_hf_token(false);
        let transport = HttpTransport::new_with_env(cfg, |_| None).unwrap();

        let req = TransferRequest::new(format!("http://{origin_addr}/start"))
            .with_header("Authorization", "Bearer top-secret-token");
        let (bytes, meta) = transport.fetch_bytes(&req).unwrap();
        assert_eq!(bytes, b"ok");
        assert_eq!(meta.status(), 200);
        assert!(meta.final_url().contains("/final"));

        origin_server.join().unwrap();
        target_server.join().unwrap();

        let headers = observed_target_headers.lock().unwrap();
        assert!(
            !headers.iter().any(|h| h.starts_with("authorization:")),
            "Authorization header leaked across host redirect: {headers:?}"
        );
    }
}
