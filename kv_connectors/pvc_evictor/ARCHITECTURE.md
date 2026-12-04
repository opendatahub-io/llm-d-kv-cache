# PVC Evictor Architecture

This document describes the internal architecture and design of the PVC Evictor.

## Overview

The PVC Evictor has two implementations:

- The legacy Python implementation is a multi-process application.
- The Go implementation is a single-process application using supervised goroutines.

The Helm chart deploys only the Python implementation. The Go implementation is a separate build and deployment path using the manifests in [deploy/](deploy/).

## Legacy Python Process Architecture

The Python implementation uses an **N+2 process architecture**, plus an optional folder-cleaner process:

```mermaid
graph TB
    subgraph "PVC Evictor Pod"
        Main[Main Process<br/>evictor.py]
        
        subgraph "Crawler Processes"
            C1[Crawler 1<br/>hex range: 0-1]
            ...
            CN[Crawler N<br/>hex range: E-F]
        end
        
        Act[Activator Process<br/>monitors disk usage]
        Del[Deleter Process<br/>batch deletion]
        
        Queue[multiprocessing.Queue<br/>file paths FIFO]
        DelEvent[deletion_event<br/>Event flag]
    end
    
    PVC[PVC Mount<br/>/kv-cache]
    
    Main -->|spawns & monitors| C1
    Main -->|spawns & monitors| CN
    Main -->|spawns & monitors| Act
    Main -->|spawns & monitors| Del
    
    C1 -..->|scan files| PVC
    CN -..->|scan files| PVC
    
    C1 -->|put file paths| Queue
    CN -->|put file paths| Queue
    
    Act -..->|check usage| PVC
    Act -->|set/clear| DelEvent
    
    Del -->|get file paths| Queue
    Del -->|check flag| DelEvent
    Del -..->|delete files| PVC
```

## Go Worker Architecture

The Go implementation runs in one operating-system process. `service.Run` starts
and supervises worker goroutines, restarting a worker if it exits unexpectedly.

```mermaid
graph TB
    subgraph "Go PVC Evictor Process"
        Main[service.Run<br/>supervised workers]

        subgraph "Crawler Goroutines"
            C1[Crawler 1<br/>hex range: 0-1]
            ...
            CN[Crawler N<br/>hex range: E-F]
        end

        Act[Activator Goroutine<br/>statfs disk usage]
        Del[Deleter Goroutine<br/>cold-file deletion]
        Clean[Folder Cleaner Goroutine<br/>optional]

        FileQueue[chan string<br/>file paths]
        FolderQueue[chan string<br/>empty directories]
        DelActive[atomic.Bool<br/>deletion active]
    end

    PVC[PVC Mount<br/>/kv-cache]

    Main -->|supervises & restarts| C1
    Main -->|supervises & restarts| CN
    Main -->|supervises & restarts| Act
    Main -->|supervises & restarts| Del
    Main -->|supervises & restarts| Clean

    C1 -..->|scan files| PVC
    CN -..->|scan files| PVC
    C1 -->|put file paths| FileQueue
    CN -->|put file paths| FileQueue
    C1 -.->|queue empty dirs| FolderQueue
    CN -.->|queue empty dirs| FolderQueue

    Act -..->|check usage| PVC
    Act -->|set/clear| DelActive

    Del -->|get file paths| FileQueue
    Del -->|check flag| DelActive
    Del -.->|queue emptied parents| FolderQueue
    Del -..->|delete files| PVC
    Clean -->|remove empty dirs| FolderQueue
    Clean -..->|remove empty dirs| PVC
```

Crawlers and the deleter share a pending-path set. A crawler claims a cold file before putting its path in `fileQueue`;
repeated sweeps skip that path while it is queued or in the deleter's batch. The deleter releases the path after the
batch is flushed, or when deletion turns off and discards an unfinished batch.

## Legacy Python Process Details

### Process Roles

#### Main Process (P0)
- **File**: `evictor.py`
- **Responsibilities**:
  - Spawn and monitor all child processes
  - Aggregate statistics from child processes
  - Log unified system status
  - Handle graceful shutdown on SIGTERM/SIGINT
  - Restart failed processes

#### Crawler Processes (P1-PN)
- **File**: `processes/crawler.py`
- **Count**: Configurable (1, 2, 4, 8, or 16)
- **Responsibilities**:
  - Discover cache files using flat fs_backend path layout
  - Filter files by hex modulo for load balancing
  - Check file access time (skip recently accessed files)
  - Queue files for deletion
  - Report statistics to main process

**Load Balancing**: Each crawler handles a specific hex modulo range:
- 8 processes: P1 handles 0x0-0x1, P2 handles 0x2-0x3, ..., P8 handles 0xE-0xF
- This ensures even distribution of work across processes

#### Activator Process (P(N+1))
- **File**: `processes/activator.py`
- **Responsibilities**:
  - Monitor disk usage using `statvfs()` (O(1) operation)
  - Set `deletion_event` when usage >= cleanup_threshold
  - Clear `deletion_event` when usage <= target_threshold
  - Report disk usage statistics to main process

**Hysteresis**: Uses two thresholds to prevent rapid on/off cycling:
- **Cleanup threshold** (default 85%): Trigger deletion ON
- **Target threshold** (default 70%): Trigger deletion OFF

#### Deleter Process (P(N+2))
- **File**: `processes/deleter.py`
- **Responsibilities**:
  - Wait for `deletion_event` to be set
  - Dequeue files from file queue
  - Batch delete files using `xargs rm -f`
  - Report deletion progress to main process

**Batch Deletion**: Groups files into batches (default 100) for efficient deletion using `xargs`.

## Inter-Process Communication

### Shared Objects

```python
# Events (shared memory, boolean flags)
deletion_event = multiprocessing.Event()  # Activator → Deleter, Crawlers
shutdown_event = multiprocessing.Event()  # Main → All processes

# Queues (pipes with pickling)
deletion_queue = multiprocessing.Queue(maxsize=10000)  # Crawlers → Deleter
result_queue = multiprocessing.Queue()  # All → Main
```

### Communication Patterns

1. **Activator → Deleter**: `deletion_event`
   - Activator sets event when disk usage high
   - Deleter checks event before processing queue

2. **Crawlers → Deleter**: `deletion_queue`
   - Crawlers put file paths into queue
   - Deleter gets file paths from queue

3. **All → Main**: `result_queue`
   - Processes send statistics to main
   - Main aggregates and logs unified status

4. **Main → All**: `shutdown_event`
   - Main sets event on SIGTERM/SIGINT
   - All processes check event in their loops

## File Discovery and Deletion Flow

### Discovery Phase (Crawlers)

```
1. Traverse flat fs_backend directory structure (rank dirs found recursively)
   ├─ {model}_{digest}_r{rank}/
   │  └─ {hhh}/
   │     └─ {hh}_g{group}/
   │        └─ {hash}.bin

2. Apply hex modulo filter
   - Each crawler handles specific hex range
   - Ensures even load distribution

3. Check file access time
   - Skip files accessed within threshold
   - Prevents deletion of "hot" cache

4. Queue file for deletion
   - Add to deletion_queue
   - Respect queue size limits
```

### Deletion Phase (Deleter)

```
1. Wait for deletion_event to be set
   - Activator sets when disk usage high

2. Dequeue files from deletion_queue
   - Batch files (default 100 per batch)
   - Use timeout to handle partial batches

3. Recheck access age using the current file timestamp
   - Skip candidates that became hot while queued; count these skips per batch
   - Use the same eligibility helper and threshold as discovery
   - Best effort: the stat check and unlink are not atomic

4. Batch delete eligible files using xargs
   - Null-terminated input for safety

5. Report progress
   - Send statistics to main process
   - Update total files deleted, bytes freed
```

### Queue Management

**When deletion is OFF**:
- Crawlers pre-fill queue to FILE_QUEUE_MIN_SIZE (default 1000)
- Allows fast deletion start when triggered
- Crawlers pause before advancing traversal once the target is full

**When deletion is ON**:
- Crawlers fill queue up to FILE_QUEUE_MAXSIZE (default 10000)
- Deleter actively processes queue
- Crawlers pause before advancing traversal if the queue is full

Both waits are shutdown-interruptible. A candidate already discovered is retained
while retrying a bounded enqueue. Queue targets are approximate across producers.
Pausing traversal also delays empty-directory discovery. The folder cleaner can
process folders already queued, and crawler statistics continue on timed pauses.

## Key Design Decisions

### 1. Multi-Process vs Multi-Threading

**Decision**: Use multiprocessing instead of threading

**Rationale**: Python GIL limits threading performance for CPU-bound file I/O operations. True parallelism is needed for multi-TB volumes, and process isolation improves reliability.

### 2. Streaming Discovery vs Pre-Scanning

**Decision**: Stream files as they are discovered

**Rationale**: Pre-scanning would require storing millions of file paths in memory. Streaming allows immediate deletion start with constant memory usage regardless of cache size, making it better suited for multi-TB deployments.

### 3. Batch Deletion vs Individual Deletion

**Decision**: Use batch deletion with `xargs rm -f`

**Rationale**: Reduces system call overhead for faster deletion throughput. Configurable batch size allows tuning, and null-terminated input handles special characters safely.

### 4. statfs() vs du for Disk Usage

**Decision**: Use `statfs()` for Go disk usage monitoring

**Rationale**: The O(1) operation provides instant results on multi-TB volumes, while `du` would take hours. Go reads `Bfree` for bytes already used and `Bavail` for space available to the cache writer, so thresholds exclude filesystem blocks reserved for privileged users.

### 5. Hex Modulo Load Balancing

**Decision**: Use first 3 hex digits for load balancing

**Rationale**: Matches the fs_backend `{hhh}/` prefix with 4096 possible values (0x000-0xFFF), providing even distribution across crawler processes using simple modulo arithmetic.

### 6. Access Time Filtering

**Decision**: Skip files accessed within threshold (default 60 minutes)

**Rationale**: Prevent deletion of recently accessed cache with a configurable
threshold, checked at discovery and again before deletion. Accurate access
timestamps must be supplied by the serving backend or mount. With mount
tracking alone, `relatime` may leave repeated reads unrecorded and `noatime`
disables automatic read updates. See [access-age guidance](README.md#hotcold-cache-strategy).
The final check is best effort, not atomic with a concurrent read or unlink.

### 7. Aggregated Logging

**Decision**: Centralize logging in main process

**Rationale**: Provides cleaner log output without interleaved messages, unified system status view that's easier to parse and monitor, and reduces overall log volume.

## Error Handling

### Graceful Degradation

1. **Cache path missing**: Walker returns no files; crawler retries on the next loop
2. **Malformed directories**: Skip and continue processing
3. **File stat errors**: Skip file and continue
4. **Batch deletion errors**: Log error, skip batch, retry in next cycle
5. **Process crashes**: Main process detects and restarts

### Shutdown Handling

1. SIGTERM/SIGINT received by main process
2. Main sets `shutdown_event` and clears `deletion_event`
3. All child processes check `shutdown_event` in their loops
4. Processes exit gracefully
5. Main waits for all processes to finish (with timeout)
6. Force terminate if processes don't exit within timeout

## See Also

- [README.md](README.md) - Overview and features
- [CONFIGURATION.md](CONFIGURATION.md) - Configuration reference
- [QUICK_START.md](QUICK_START.md) - Deployment guide
