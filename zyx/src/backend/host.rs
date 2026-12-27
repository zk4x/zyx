// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use super::{Buffer, ChunkId, ChunkPool, MemCtx, Placement, Pool};
use crate::{error::BackendError, shape::Dim};
use std::sync::{Arc, Mutex, OnceLock, atomic::AtomicU64};

// ── Global state ──────────────────────────────────────────────────────────────

/// Process-wide global host pool. Owned here — `mod.rs` only holds the `Pool::Host` handle.
static HOST_POOL: OnceLock<Mutex<HostMemoryPool>> = OnceLock::new();

#[derive(Debug)]
pub struct HostBuffer {
    data: Box<[u8]>,
}

#[derive(Debug)]
pub struct HostMemoryPool {
    pub(super) chunks: ChunkPool,
}

pub(super) fn alloc_buffer(bytes: usize) -> HostBuffer {
    HostBuffer { data: vec![0u8; bytes].into_boxed_slice() }
}

/// Constructs the global host pool. Infallible — `Host` is always available.
pub(super) fn ensure_pool() -> HostMemoryPool {
    let total_bytes = detect_host_memory_bytes();
    if super::debug_backends() {
        println!("[host] initialized");
        println!("[host] device total memory: {} MB", total_bytes / (1024 * 1024));
    }
    HostMemoryPool { chunks: ChunkPool::new(Pool::Host, Arc::new(AtomicU64::new(total_bytes))) }
}

pub(super) fn pool() -> &'static Mutex<HostMemoryPool> {
    HOST_POOL.get_or_init(|| Mutex::new(ensure_pool()))
}

/// Copy executing a transfer into the host pool, matching on the source
/// pool: host memcpys directly, disk reads straight from the file
/// mapping, CUDA DMAs straight into the destination, every other
/// source is later work. The destination is always host-resident.
/// Single-shard placements only. Needs no device init — the host pool
/// is always available, which is what makes [`super::Dev::Host`] work
/// with every compute backend configured out.
pub(super) fn copy(src: &Placement, dst: &Placement, bytes: Dim) -> Result<(), BackendError> {
    debug_assert!(bytes >= 0, "host copy of negative bytes");
    let host = pool();
    let mut pool = super::lock(Pool::Host, host);
    let [src_shard] = &src.shards[..] else {
        todo!("host copy of multi-shard source placement")
    };
    let [dst_shard] = &dst.shards[..] else {
        todo!("host copy of multi-shard destination placement")
    };
    debug_assert_eq!(dst_shard.pool, Pool::Host, "host copy destination is not host-resident");
    let dst_ptr = unsafe { pool.buffer_ptr_mut(dst_shard.chunk).add(dst_shard.offset) };
    match src_shard.pool {
        Pool::Host => {
            let src_bytes = pool.get_buffer(src_shard.chunk);
            assert!(src_shard.offset + bytes as usize <= src_bytes.len(), "host copy source extent exceeded");
            let src_ptr = unsafe { src_bytes.as_ptr().add(src_shard.offset) };
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, bytes as usize);
            }
        }
        Pool::Disk => {
            // Straight into the destination: the mapping is the source,
            // no staging buffer. The extent holds exact tensor bytes only.
            let disk = super::disk::pool();
            let mut dpool = super::lock(Pool::Disk, disk);
            let n = (bytes as usize).min(dpool.buffer_bytes(src_shard.chunk) as usize - src_shard.offset);
            dpool.pool_to_host_at(src_shard.chunk, src_shard.offset, unsafe { std::slice::from_raw_parts_mut(dst_ptr, n) })?;
        }
        Pool::Cuda(id) => {
            // Device-to-host DMA straight into the destination, no
            // staging buffer: the worker drains the stream first, the
            // reply arrives after the data did.
            assert_eq!(src_shard.offset, 0, "host copy from CUDA with a nonzero source offset");
            let cuda = super::cuda::pool(id)?;
            let mut cpool = super::lock(Pool::Cuda(id), cuda);
            cpool.pool_to_host(src_shard.chunk, unsafe { std::slice::from_raw_parts_mut(dst_ptr, bytes as usize) })?;
        }
        Pool::OpenCL(id) => {
            // Device-to-host read straight into the destination, no
            // staging buffer: the worker drains every queue first, the
            // reply arrives after the data did.
            assert_eq!(src_shard.offset, 0, "host copy from OpenCL with a nonzero source offset");
            let ocl = super::opencl::pool(id)?;
            let mut opool = super::lock(Pool::OpenCL(id), ocl);
            opool.pool_to_host(src_shard.chunk, unsafe { std::slice::from_raw_parts_mut(dst_ptr, bytes as usize) })?;
        }
        Pool::TT(id) => {
            // Device DRAM read straight into the destination, no staging
            // buffer: `Pool::TT` chunks are the card's GDDR6, never host memory.
            assert_eq!(src_shard.offset, 0, "host copy from TT with a nonzero source offset");
            let tt = super::tenstorrent::pool(id)?;
            let mut tpool = super::lock(src_shard.pool, tt);
            // SAFETY: the destination is a host chunk of `bytes` bytes (the
            // caller sized the allocation); the read fills at most that much.
            tpool.pool_to_host(src_shard.chunk, unsafe { std::slice::from_raw_parts_mut(dst_ptr, bytes as usize) })?;
        }
        Pool::Vulkan(id) => {
            let vk = super::vulkan::pool(id)?;
            let mut vpool = super::lock(Pool::Vulkan(id), vk);
            vpool.pool_to_host_at(
                src_shard.chunk,
                src_shard.offset,
                unsafe { std::slice::from_raw_parts_mut(dst_ptr, bytes as usize) },
            )?;
        }
        #[cfg(feature = "wgpu")]
        Pool::WGPU(id) => {
            super::wgpu::flush_pending(id)?;
            let wgpu = super::wgpu::pool(id)?;
            let mut wp = super::lock(src_shard.pool, wgpu);
            wp.pool_to_host_at(
                src_shard.chunk,
                src_shard.offset,
                unsafe { std::slice::from_raw_parts_mut(dst_ptr, bytes as usize) },
            )?;
        }
    }
    Ok(())
}

fn detect_host_memory_bytes() -> u64 {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            if kb > 0 {
                return kb * 1024;
            }
        }
    }
    1024 * 1024 * 1024
}

impl HostMemoryPool {
    pub fn free_bytes(&self) -> Dim {
        self.chunks.free_bytes()
    }

    pub fn allocate(&mut self, bytes: Dim) -> Result<ChunkId, BackendError> {
        let mut ctx = MemCtx::Host;
        self.chunks.allocate(&mut ctx, bytes)
    }

    /// Insert an already-filled buffer.
    pub fn insert(&mut self, buf: Box<[u8]>) -> ChunkId {
        let bytes = buf.len();
        self.chunks.insert_live(Buffer::Host(HostBuffer { data: buf }), bytes)
    }

    /// Put single buffer into the free list
    pub fn release(&mut self, buffer_id: ChunkId) {
        self.chunks.release(buffer_id);
    }

    /// Free all buffers in the free list at once
    pub fn dispose(&mut self) {
        let mut ctx = MemCtx::Host;
        self.chunks.dispose(&mut ctx);
    }

    pub fn pool_to_host(&mut self, src: ChunkId, dst: &mut [u8]) -> Result<(), BackendError> {
        let buffer = self.get_buffer(src);
        let len = dst.len().min(buffer.len());
        dst[..len].copy_from_slice(&buffer[..len]);
        Ok(())
    }

    pub fn get_buffer(&self, id: ChunkId) -> &[u8] {
        &self.chunks.chunks[id].buffer.host().data
    }

    /// Get a mutable raw pointer to the buffer's data
    pub fn buffer_ptr_mut(&mut self, id: ChunkId) -> *mut u8 {
        let Buffer::Host(buffer) = &mut self.chunks.chunks[id].buffer else {
            unreachable!("host pool contains a non-host buffer")
        };
        buffer.data.as_mut_ptr()
    }
}
