//! Scoped API token management Protobuf v3 messages.

#[derive(Clone, PartialEq, ::prost::Message)]
pub struct CreateTokenRequest {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(string, tag = "2")]
    pub role: String,
    #[prost(string, repeated, tag = "3")]
    pub space_patterns: Vec<String>,
    #[prost(uint64, tag = "4")]
    pub ttl_sec: u64,
}

#[derive(Clone, PartialEq, ::prost::Message)]
pub struct TokenInfoProto {
    #[prost(string, tag = "1")]
    pub id: String,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(string, tag = "3")]
    pub token_preview: String,
    #[prost(string, tag = "4")]
    pub role: String,
    #[prost(string, repeated, tag = "5")]
    pub space_patterns: Vec<String>,
    #[prost(int64, tag = "6")]
    pub created_at_ms: i64,
    #[prost(bool, tag = "7")]
    pub has_expiry: bool,
    #[prost(int64, tag = "8")]
    pub expires_at_ms: i64,
}

#[derive(Clone, PartialEq, ::prost::Message)]
pub struct CreateTokenResponse {
    #[prost(string, tag = "1")]
    pub token: String,
    #[prost(message, optional, tag = "2")]
    pub info: Option<TokenInfoProto>,
}

#[derive(Clone, PartialEq, ::prost::Message)]
pub struct ListTokensRequest {}

#[derive(Clone, PartialEq, ::prost::Message)]
pub struct ListTokensResponse {
    #[prost(message, repeated, tag = "1")]
    pub tokens: Vec<TokenInfoProto>,
}

#[derive(Clone, PartialEq, ::prost::Message)]
pub struct RevokeTokenRequest {
    #[prost(string, tag = "1")]
    pub token_id: String,
}

#[derive(Clone, PartialEq, ::prost::Message)]
pub struct RevokeTokenResponse {
    #[prost(string, tag = "1")]
    pub token_id: String,
    #[prost(bool, tag = "2")]
    pub revoked: bool,
}
