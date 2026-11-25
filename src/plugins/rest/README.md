<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NIXL REST Plugin

The REST backend connects NIXL to Scality AI Connector endpoints. Like the
OBJ, AZURE_BLOB and INFINIA backends it exposes object segments (`OBJ_SEG`),
so a client that picks its object backend by name uses it unchanged. Each
transfer is split into two planes:

- **Data plane (RDMA):** the object bytes move directly between the local
  buffer (DRAM or GPU memory) and the storage server over RDMA DC (Dynamically
  Connected), zero-copy, so GPU memory needs no staging copy through the host.
  The storage server performs the one-sided RDMA operations; this side only
  registers memory.
- **Control plane (HTTP):** a header-only request tells the server *what* to do
  (`PUT`/`GET` of an object). The RDMA descriptor, which describes the registered
  buffer range, travels in an `x-scal-rdma` header. The body is empty. The
  RDMA descriptor is fully compatible with the cuObject one: the connector
  builds it itself with libibverbs, in the same DC format the cuObject library
  generates, so a server that accepts cuObject descriptors accepts it unchanged.

```text
  local buffer (DRAM/VRAM) <----- RDMA (server-driven) -----> Scality endpoint
                                                                   ^
  control: HTTP PUT/GET {endpoint}/{object_id}                     |
           header  x-scal-rdma: <descriptor> ----------------------+
           body    (empty)
```

The connector speaks Scality's own REST dialect. It is **not** an S3 client and
uses neither the AWS SDK nor AWS authentication.

## Prerequisites

- An RDMA NIC with DC support (NVIDIA ConnectX, `mlx5`), reachable by the
  Scality endpoint, whose kernel driver lets a process change the tag of the
  memory keys it creates (see [Request keys](#request-keys)).
- For GPU memory, one of:
  - DMA-BUF, used first: Linux 5.12 or later and an NVIDIA driver that exports
    DMA-BUF (typically the open kernel modules);
  - the `nvidia_peermem` kernel module (GPUDirect RDMA peer memory), used when
    DMA-BUF is not available.

- A reachable Scality AI Connector endpoint.
- Build dependencies: `libcurl` 7.68 or later, `libibverbs` from an rdma-core that
  defines `IBV_ACCESS_RELAXED_ORDERING`, `libmlx5` with
  `MLX5DV_MKEY_INIT_ATTR_FLAGS_UPDATE_TAG`.

## Building

The plugin is part of NIXL's standard Meson build and is compiled when its
dependencies are found at configure time:

```sh
meson setup build
ninja -C build
```

Otherwise it is skipped, and `REST` is missing from the available backends.

## Configuration

The backend is created as `REST` and configured through its `customParams`.

**Required**

| Parameter | Meaning |
|---|---|
| `endpoint_override` | Base URL of the connector, e.g. `http://10.0.0.1:10000`, or a comma-separated list of them (see [Several endpoints](#several-endpoints)). |

**HTTP requests (optional)**

| Parameter | Default | Meaning |
|---|---|---|
| `max_inflight` | `min(512, RLIMIT_NOFILE / 4)` | Cap on requests running at once. Each holds a connection and therefore a file descriptor, so the default is clamped to a share of `RLIMIT_NOFILE`; excess requests queue and start as slots free. `0` disables the cap. |
| `num_threads` | `max(2, cpu_threads / 4)` | Size of the callback worker pool (see [Concurrency model](#concurrency-model)). |
| `request_timeout_ms` | `2000` | Limit on each request, connection included (connecting itself is limited to 1 s). A stalled request fails after this instead of holding its transfer; for a cache, falling back is faster than waiting. |

**Transfers (optional)**

| Parameter | Default | Meaning |
|---|---|---|
| `dram_rdma` | `true` | Whether DRAM transfers use RDMA. With `false`, a DRAM READ uses a plain HTTP GET with nothing pinned: no MR, and no NIC list needed at all. A DRAM WRITE is refused, because there is no plain-HTTP upload. This is for callers whose host buffers hold metadata, where an `ibv_reg_mr` per rail costs more than the read itself. VRAM always uses RDMA. |
| `split_size` | `0` (no splitting) | Bytes per object request. When non-zero, a READ descriptor of any size is cut into requests of at most this, on boundaries aligned in the object's own offset space. Pieces past the end of a shorter object read nothing. WRITE is never split. `0` disables splitting. Set it when one transfer saturates a NIC, to spread it over several (see [Multi-NIC](#multi-nic)). |

**RDMA (optional)**

| Parameter | Default | Meaning |
|---|---|---|
| `nic_affinity` | `gpu` | NICs GPU memory uses. `gpu` keeps each request on the NICs affine to its GPU (see [Multi-NIC](#multi-nic)); `all` spreads it over every NIC, like host memory, crossing NUMA nodes when it must. |
| `rdma_dc_key` | from `cufile.json`, else `0xffeeddcc` | DC access key the server's DCI side must present, in hex (e.g. `0xffeeddcc`). |
| `rdma_nics` | from `cufile.json` | NICs to register memory on: comma-separated IPv4 addresses or device names, e.g. `10.10.40.208,10.10.48.208` or `mlx5_1,mlx5_2`. |
| `rdma_sl` | from rdma_cm | RoCE service level (0-15). Selects the egress priority under PCP trust. See [RoCE priority](#roce-priority). |
| `rdma_traffic_class` | from rdma_cm | RoCE traffic class, the IP ToS byte (0-255, DSCP = value >> 2). Selects the priority under DSCP trust. See [RoCE priority](#roce-priority). |

Requests are issued to `{endpoint}/{object_id}`.

### Several endpoints

With a list such as
`endpoint_override = http://10.0.0.1:10000,http://10.0.0.2:10000`, requests go
to the endpoints in turn. When a request cannot connect to its endpoint
(connection refused, host unreachable, or no connection within 1 s), it is
sent to the next endpoint, still within its `request_timeout_ms`. That endpoint
is then skipped for 5 s, after which requests try it again. When none of them
can be connected to, the request fails.

Only a request that never reached the server moves to another endpoint. One
that was sent and then failed or timed out fails, PUT included, as it does with
a single endpoint: the server may have acted on it. All endpoints must serve
the same objects.

Example (parameters as passed to the REST backend):

```ini
endpoint_override = http://10.0.0.1:10000
rdma_nics         = mlx5_1,mlx5_2
```

When `rdma_nics` or `rdma_dc_key` is unset, the value is read from the
`rdma_dev_addr_list` and `rdma_dc_key` keys of `cufile.json`
(`$CUFILE_ENV_PATH_JSON`, else `/etc/cufile.json`), so a host already configured
for GPUDirect Storage RDMA needs no extra settings. The NIC list is only needed
once DRAM or VRAM is registered.

## Example

This Python example writes a GPU buffer to an object, then reads the object back
into the buffer.

```python
import torch
from nixl import nixl_agent, nixl_agent_config

agent = nixl_agent("client", nixl_agent_config(backends=[]))
agent.create_backend(
    "REST",
    {
        "endpoint_override": "http://10.0.0.1:10000",
        "rdma_nics": "mlx5_1,mlx5_2",
    },
)

size = 8 * 1024 * 1024
buf = torch.ones(size, dtype=torch.uint8, device="cuda:0")
local = agent.register_memory(buf)
# One object with the key "block-0". Transfers refer to it by its device ID, 0.
obj = agent.register_memory([(0, size, 0, "block-0")], "OBJ")


def run(op):
    # The NIC reads and writes the buffer outside the CUDA stream, so the GPU work
    # on the buffer must be finished first.
    torch.cuda.synchronize(buf.device)
    # The remote agent is the agent itself: the object store is local to it.
    handle = agent.initialize_xfer(op, local.trim(), obj.trim(), "client")
    state = agent.transfer(handle)
    while state == "PROC":
        state = agent.check_xfer_state(handle)
    agent.release_xfer_handle(handle)
    assert state == "DONE", f"{op} failed"


run("WRITE")  # buffer -> object
buf.zero_()
run("READ")  # object -> buffer
assert bool((buf == 1).all())

agent.deregister_memory(obj)
agent.deregister_memory(local)
```

## Concurrency model

A single poller thread drives all HTTP requests through libcurl's multi
interface, so the in-flight request count does not depend on `num_threads`
(the bulk data moves over RDMA; HTTP only carries the header-only command). Each
completed request's callback runs in a worker pool sized by `num_threads`, so a
slow callback cannot stall the poller. The default is sufficient for
lightweight callbacks.

At most `max_inflight` requests run at once; the rest wait in a queue and start
as running ones complete. At teardown the client logs the peak number of
running and waiting requests: a non-zero `peak_pending` means the cap was the
binding constraint.

The cap is per backend instance, and every running request holds its own
connection. A host running N workers (for example one vLLM process per GPU,
each with its own NIXL agent) therefore opens up to N × `max_inflight`
connections to the endpoint: 16 workers at the default of 512 is 8192. If the
endpoint limits connections per client, lower `max_inflight` accordingly.

## Multi-NIC

The connector opens one DC target per NIC. It registers each buffer on each NIC
that the buffer can use (see below), with one memory region per NIC that covers
the whole buffer. The NIC a request travels on is chosen when its RDMA descriptor
is built, so consecutive requests against one buffer spread across the rails:
each request goes to the NIC that has carried the fewest so far.

Without splitting, one READ descriptor is one request and so travels on one NIC.
When the storage can serve a single transfer faster than one NIC carries it, set
`split_size`: the descriptor is cut into several requests, which spread across
the NICs the buffer can use, so a single READ that spans at least as many
`split_size` pieces as the buffer has usable NICs uses all of them. For VRAM
these are only the NICs affine to its GPU (see below).

GPU memory uses only the NICs affine to its GPU: the ones sharing its PCIe
switch when such a NIC exists, else every NIC on the GPU's NUMA node. GPU memory
uses NICs on other NUMA nodes only in these cases:

- no NIC is on the GPU's NUMA node: the buffer uses all the NICs;
- the GPU's NUMA node is unknown: the buffer uses all the NICs;
- none of the affine NICs could register the buffer: the buffer uses the other
  NICs;
- `nic_affinity=all`: every request picks among all the NICs.

Host memory has no affinity and spreads over all NICs, on every NUMA node.

Bonded (LAG) NICs are detected from sysfs; one DCT QP is created per physical
port and RDMA descriptors cycle through them, so the distinct DCT numbers feed the
hardware bond hash (DCT QPs cannot be pinned to a physical port directly).

## RoCE priority

The connector marks RoCE traffic the way the host marks rdma_cm (RC) traffic,
as the Scality server does, so one host setting covers both and any other RDMA
application on the host. For each NIC, it resolves an RDMA route from the
address of the GID it uses and takes the service level and traffic class
rdma_cm picks:

- the traffic class (IP ToS byte, DSCP = value >> 2) is the port's rdma_cm
  default, `/sys/kernel/config/rdma_cm/<device>/ports/<port>/default_roce_tos`;
- the service level is the egress priority of the address's interface, from its
  VLAN egress map or DCB.

Both are logged per NIC at startup (`sends with RoCE SL ..., traffic class
...`). When the route cannot be resolved, the NIC sends with SL 0 and traffic
class 0, and a warning says why. For NVIDIA's standard lossless RoCE setup
(priority 3 with PFC, DSCP 26), set `default_roce_tos` to `106` (DSCP 26 plus
the ECN-capable bit) on each port:

```sh
mkdir -p /sys/kernel/config/rdma_cm/mlx5_1
echo 106 > /sys/kernel/config/rdma_cm/mlx5_1/ports/1/default_roce_tos
```

MLNX_OFED's `cma_roce_tos -d mlx5_1 -t 106` does the same.

`rdma_sl` and `rdma_traffic_class` override the service level and traffic class
on every NIC, each on its own; with both set, no route is resolved. Set them
only when the host's rdma_cm settings cannot be changed, and to the values the
server's host uses, or the two ends of a transfer are marked differently.

These settings only mark what this side sends: the data of a WRITE, which the
server reads from the local buffer, and RDMA acknowledgements. The data of a
READ is written into the local buffer by the server, so its priority follows
the server's own RoCE settings.

## How a transfer works

1. **Register memory.** Local DRAM or VRAM buffers are registered for RDMA on
   the NICs they can use (see [Multi-NIC](#multi-nic)); remote object segments
   are mapped to their object ids.
2. **Prepare.** The connector cuts the transfer into requests and checks that
   each buffer range is registered (no data moves yet).
3. **Post.** The connector queues an HTTP `PUT`/`GET` per request and returns
   immediately. When a request starts, at most `max_inflight` at a time, it opens
   a key for the buffer range (see [Request keys](#request-keys)), builds the
   RDMA descriptor with it, and sends the request with the descriptor in the
   `x-scal-rdma` header. The server performs the RDMA read or write on the
   buffer. A prepared transfer posted again gets new keys, so its requests may
   use other NICs.
4. **Poll.** When a request finishes, its key is closed. The transfer stays in
   progress until every part has finished. It then reports success, or the
   first error if a part failed. Before a READ into VRAM reports success, the
   connector makes the server's RDMA writes visible to the GPU with
   `cuFlushGPUDirectRDMAWrites`, so a kernel launched next sees the data. The
   flush is skipped on platforms that already order those writes.

## Request keys

The server reads or writes the buffer through the key carried by the RDMA
descriptor. The key of the buffer's registration would stay valid as long as
the buffer is registered: a server that performs its RDMA late, after the
request failed or timed out, would still reach the buffer. So each request
gets a key of its own, and the key is closed before the request reports its
outcome. Once a transfer reports, success or failure, no RDMA of its requests
can reach the buffer any more: the server fails them instead. The buffer can be
reused at once.

A key is an `mlx5` indirect memory key that points at the request's range.
Opening and closing it are local NIC operations of about a microsecond each.
A key opens only when its request starts, so a NIC holds at most about
`max_inflight` open keys, however many requests are queued. Creating a key
takes about 350 µs, so each NIC creates 64 when the backend starts, and more
only when more requests run on it at once.
The key's address space starts at 0, so the descriptor carries address 0. A
key's remote key changes each time it opens, and a value comes back only after
at least 60 seconds.

This works around limits of the RDMA stack, explained in `dc_request_keys.h`:

- A memory window, the standard way to give a key per request, cannot be used.
  The kind that can be revoked quickly only accepts access through the queue
  pair that created it, and the server's RDMA arrives through the DC target.
  The other kind cannot be created from a DC queue pair by rdma-core, and Linux
  refuses it on DMA-BUF registrations, which GPU memory uses.
- rdma-core configures `mlx5` keys only from an RC queue pair. Each NIC has
  one, connected to itself and used only for that; it sends nothing on the
  network.

## Limitations

- **DC transport only**; there is no RC fallback.
- The cuObject RDMA descriptor's SIZE field is 32 bits, so a single request is
  at most 4 GiB - 1 byte (0xFFFFFFFF == 4294967295).
  A READ stays below it as long as a non-zero `split_size` does; an unsplit READ
  or a WRITE, which is never split, is limited to 4 GiB - 1 byte per descriptor.
- A WRITE creates or replaces the whole object; there is no partial-object
  write. Whether an existing key can be overwritten depends on the endpoint's
  configuration.
- A buffer can be registered more than once only with the same address and
  length. A registration that starts at the same address as an existing one but
  has a different length is refused. Register the buffer once, or register
  sub-ranges that start at different addresses.
- A buffer cannot be deregistered while a transfer on it is running: its
  requests' keys point into its registration.

## Troubleshooting

| Symptom (in logs) | Potential cause / fix |
|---|---|
| `'endpoint_override' parameter is required` | Set `endpoint_override` in `customParams`. |
| `RDMA requires a NIC list` | Set `rdma_nics`, or `rdma_dev_addr_list` in `cufile.json`. |
| `ibverbs_dc: no RDMA device found for NIC` | The IPv4 address or device name matches no local RDMA device. |
| `ibverbs_dc: ibv_reg_mr failed on <nic>` for VRAM | Neither registration path works for GPU memory: load `nvidia_peermem`, or use a kernel and NVIDIA driver with DMA-BUF support. |
| `ibverbs_dc: no request keys on <nic>: mlx5dv_create_mkey: ...` | The NIC is left out. With `the mlx5 driver cannot change a key's tag`, the kernel's `mlx5` driver is too old for [request keys](#request-keys): update it. |
| `ibverbs_dc: a request key on <nic> could not be closed` | The request fails, and its buffer can no longer be deregistered: the server might still reach it. Do not reuse that buffer. |
| `ibverbs_dc: <ptr> still has <n> request key(s) open; not deregistering it` | The buffer was deregistered while one of its transfers was still running, or after a key could not be closed. |
| `GPUDirect RDMA writes are not ordered and cannot be flushed` | The GPU or driver offers no host-side flush, and the platform does not order RDMA writes for the GPU: a kernel launched right after a read may see stale data. Use a driver with `cuFlushGPUDirectRDMAWrites` (CUDA 11.3 or later). |
| `restClient: cannot connect to <endpoint> (...); sending to the other endpoints` | That endpoint is down or unreachable. Requests use the other endpoints of `endpoint_override` and try it again 5 s later. |
| `restClient: first connect failure. fds open=...` | Open descriptors close to the soft limit: lower `max_inflight` or raise `ulimit -n`. Far below it: the endpoint could not be reached; see the `curl says` text in the log. |
| `<op>: failed url=<url> curl_code=<n> http_code=<n>` | The HTTP call failed. A non-2xx `http_code` comes from the server; check the object id and endpoint URL. |

## For contributors

| File | Role |
|---|---|
| `rest_plugin.cpp` | Plugin entry point. |
| `rest_backend.{h,cpp}` | `nixlRestEngine`: the backend (register / prepare / post / check). |
| `rest_client.{h,cpp}` | `restClient`: the libcurl control-plane client, behind the `iRestClient` interface (also the test-injection seam). |
| `rdma_descriptor_provider.h` | `iRdmaDescriptorProvider`: the data-plane interface. |
| `dc_descriptor_provider.{h,cpp}` | `dcDescriptorProvider`: in-process libibverbs DC implementation. |
| `dc_request_keys.{h,cpp}` | `dcRequestKeys`: the per-request keys of one NIC, and why they are built this way. |
| `dc_descriptor.h` | DC RDMA descriptor wire format, as generated by cuObject, free of libibverbs. |
| `cufile_nics.h` | `cufile.json` readers for `rdma_dev_addr_list` and `rdma_dc_key`. |
