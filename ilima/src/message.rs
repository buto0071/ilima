use serde::{Deserialize, Serialize};
use crate::scheduler::NodeCapabilities;

#[derive(Debug, Serialize, Deserialize, Clone)]
pub enum Message {
    NodeHeartbeat {
        rpc_port: u16,
        capabilities: NodeCapabilities,
    },
}
