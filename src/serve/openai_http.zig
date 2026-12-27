//! Zero-Python Native Pure-Zig HTTP/1.1 OpenAI-Compatible Inference Server.
//!
//! Endpoints:
//! - `GET  /health`              -> engine health, model ID, vocab size, `zero_python: true`
//! - `GET  /v1/models`           -> OpenAI model listing
//! - `POST /v1/completions`      -> string / []string / []u32 prompt, `n` in 1..32, logprobs, timings
//! - `POST /v1/chat/completions` -> ChatML / Inkling-2 / Llama-3 formatting, `message`, timings
//!
//! Decoupled from CUDA and from `src/core/tokenizer.zig`'s file path via the `Backend` and
//! `Tokenizer` interfaces so this file compiles and runs standalone (`zig test src/serve/openai_http.zig`)
//! while accepting `*BpeTokenizer` directly when wired into `src/main.zig`.

const std = @import("std");
const builtin = @import("builtin");

pub const MAX_SAMPLES_PER_REQUEST: usize = 32;
pub const MAX_TOKENS_LIMIT: usize = 1_048_576;
pub const MAX_TOP_K: i32 = 64;
pub const DEFAULT_MAX_CONCURRENT_CONNECTIONS: usize = 64;
pub const DEFAULT_READ_TIMEOUT_SEC: u32 = 30;
pub const DEFAULT_WRITE_TIMEOUT_SEC: u32 = 60;

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
};

pub const Tokenizer = struct {
    ctx: *anyopaque,
    vocab_size: usize,
    eos_token_id: ?u32 = null,
    encodeFn: *const fn (ctx: *anyopaque, allocator: std.mem.Allocator, text: []const u8, parse_special: bool) anyerror![]u32,
    decodeFn: *const fn (ctx: *anyopaque, allocator: std.mem.Allocator, token_ids: []const u32, skip_special: bool) anyerror![]u8,
    formatChatFn: *const fn (ctx: *anyopaque, allocator: std.mem.Allocator, messages: []const ChatMessage) anyerror![]u8,

    /// Zero-boilerplate adapter for `*BpeTokenizer` (or any compatible tokenizer pointer).
    pub fn fromBpe(tok: anytype) Tokenizer {
        const Ptr = @TypeOf(tok);
        const Child = @typeInfo(Ptr).pointer.child;
        const Adapter = struct {
            fn enc(ctx: *anyopaque, allocator: std.mem.Allocator, text: []const u8, parse_special: bool) anyerror![]u32 {
                const self: *Child = @ptrCast(@alignCast(ctx));
                return self.encode(allocator, text, parse_special);
            }
            fn dec(ctx: *anyopaque, allocator: std.mem.Allocator, token_ids: []const u32, skip_special: bool) anyerror![]u8 {
                const self: *Child = @ptrCast(@alignCast(ctx));
                return self.decode(allocator, token_ids, skip_special);
            }
            fn fmtChat(ctx: *anyopaque, allocator: std.mem.Allocator, messages: []const ChatMessage) anyerror![]u8 {
                const self: *Child = @ptrCast(@alignCast(ctx));
                const TargetSlice = @typeInfo(@TypeOf(Child.formatChatMessages)).@"fn".params[2].type.?;
                const TargetMsg = @typeInfo(TargetSlice).pointer.child;
                if (TargetMsg == ChatMessage) {
                    return self.formatChatMessages(allocator, messages);
                }
                const conv = try allocator.alloc(TargetMsg, messages.len);
                defer allocator.free(conv);
                for (messages, 0..) |m, i| {
                    conv[i] = .{ .role = m.role, .content = m.content };
                }
                return self.formatChatMessages(allocator, conv);
            }
        };
        return .{
            .ctx = @constCast(tok),
            .vocab_size = tok.vocabSize(),
            .eos_token_id = tok.eosTokenId(),
            .encodeFn = Adapter.enc,
            .decodeFn = Adapter.dec,
            .formatChatFn = Adapter.fmtChat,
        };
    }

    pub fn vocabSize(self: Tokenizer) usize {
        return self.vocab_size;
    }

    pub fn eosTokenId(self: Tokenizer) ?u32 {
        return self.eos_token_id;
    }

    pub fn encode(self: Tokenizer, allocator: std.mem.Allocator, text: []const u8, parse_special: bool) ![]u32 {
        return self.encodeFn(self.ctx, allocator, text, parse_special);
    }

    pub fn decode(self: Tokenizer, allocator: std.mem.Allocator, token_ids: []const u32, skip_special: bool) ![]u8 {
        return self.decodeFn(self.ctx, allocator, token_ids, skip_special);
    }

    pub fn formatChatMessages(self: Tokenizer, allocator: std.mem.Allocator, messages: []const ChatMessage) ![]u8 {
        return self.formatChatFn(self.ctx, allocator, messages);
    }
};

fn coerceTokenizer(tok: anytype) Tokenizer {
    const T = @TypeOf(tok);
    if (T == Tokenizer) return tok;
    if (T == *Tokenizer or T == *const Tokenizer) return tok.*;
    return Tokenizer.fromBpe(tok);
}

pub const HealthInfo = struct {
    ok: bool = true,
    status: []const u8 = "ok",
    detail: ?[]const u8 = null,
};

pub const GenerateRequest = struct {
    prompt_tokens: []const u32,
    max_tokens: usize = 128,
    temperature: f32 = 0.0,
    top_k: i32 = 64,
    top_p: f32 = 1.0,
    n: usize = 1,
    seed: u64 = 42,
    stop_token_ids: []const u32 = &.{},
};

pub const ChoiceResult = struct {
    tokens: []u32, // owned by allocator
    logprobs: []f32, // owned by allocator (empty if unavailable)
    finish_reason: []const u8, // "stop" | "length"
};

pub const GenerateResponse = struct {
    choices: []ChoiceResult,
    prefill_ms: f64,
    decode_ms: f64,
    prefill_tok_per_s: f64,
    decode_tok_per_s: f64,
};

pub const Backend = struct {
    ctx: *anyopaque,
    model_id: []const u8,
    generateFn: *const fn (ctx: *anyopaque, allocator: std.mem.Allocator, req: GenerateRequest) anyerror!GenerateResponse,
    healthFn: ?*const fn (ctx: *anyopaque) HealthInfo = null,
};

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    max_header_bytes: usize = 64 * 1024,
    max_body_bytes: usize = 16 * 1024 * 1024,
    reuse_address: bool = true,
    max_concurrent_connections: usize = DEFAULT_MAX_CONCURRENT_CONNECTIONS,
    read_timeout_sec: u32 = DEFAULT_READ_TIMEOUT_SEC,
    write_timeout_sec: u32 = DEFAULT_WRITE_TIMEOUT_SEC,
};

// ---------------------------------------------------------------------------
// Connection worker tracker (clean join, zero detached threads, zero leaks)
// ---------------------------------------------------------------------------

const WorkerNode = struct {
    handle: *ServerHandle,
    stream: std.net.Stream,
    thread: ?std.Thread = null,
    done: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    next: ?*WorkerNode = null,
};

pub const ServerHandle = struct {
    allocator: std.mem.Allocator,
    config: ServerConfig,
    tokenizer: Tokenizer,
    backend: Backend,
    server: std.net.Server,
    accept_thread: ?std.Thread = null,
    stop_requested: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    backend_mutex: std.Thread.Mutex = .{},
    workers_mutex: std.Thread.Mutex = .{},
    workers_head: ?*WorkerNode = null,
    active_connections: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    req_counter: std.atomic.Value(u64) = std.atomic.Value(u64).init(1),
    stopped: bool = false,

    pub fn start(
        allocator: std.mem.Allocator,
        config: ServerConfig,
        tokenizer: anytype,
        backend: Backend,
    ) !*ServerHandle {
        const addr = try std.net.Address.parseIp(config.host, config.port);
        var net_server = try addr.listen(.{ .reuse_address = config.reuse_address });
        errdefer net_server.deinit();

        const self = try allocator.create(ServerHandle);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .config = config,
            .tokenizer = coerceTokenizer(tokenizer),
            .backend = backend,
            .server = net_server,
        };
        self.accept_thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    pub fn boundPort(self: *const ServerHandle) u16 {
        return self.server.listen_address.getPort();
    }

    pub fn boundAddress(self: *const ServerHandle) std.net.Address {
        return self.server.listen_address;
    }

    pub fn stop(self: *ServerHandle) void {
        if (self.stopped) return;
        self.stopped = true;
        self.stop_requested.store(true, .release);

        // Wake up blocking accept() via a self-connect to the bound port.
        var wake_addr = self.server.listen_address;
        if (wake_addr.any.family == std.posix.AF.INET and wake_addr.in.sa.addr == 0) {
            wake_addr = std.net.Address.initIp4(.{ 127, 0, 0, 1 }, self.boundPort());
        } else if (wake_addr.any.family == std.posix.AF.INET6 and std.mem.allEqual(u8, &wake_addr.in6.sa.addr, 0)) {
            wake_addr = std.net.Address.initIp6(.{0} ** 15 ++ .{1}, self.boundPort(), 0, 0);
        }
        if (std.net.tcpConnectToAddress(wake_addr)) |s| {
            s.close();
        } else |_| {}

        if (self.accept_thread) |t| {
            t.join();
            self.accept_thread = null;
        }

        // Join all remaining worker threads.
        while (true) {
            self.workers_mutex.lock();
            const node = self.workers_head;
            if (node) |n| self.workers_head = n.next;
            self.workers_mutex.unlock();

            const n = node orelse break;
            if (n.thread) |t| t.join();
            self.allocator.destroy(n);
        }

        self.server.deinit();
        self.allocator.destroy(self);
    }

    fn sweepCompletedWorkers(self: *ServerHandle) void {
        var to_join: ?*WorkerNode = null;
        self.workers_mutex.lock();
        var prev: ?*WorkerNode = null;
        var cur = self.workers_head;
        while (cur) |node| {
            const nxt = node.next;
            if (node.done.load(.acquire)) {
                if (prev) |p| {
                    p.next = nxt;
                } else {
                    self.workers_head = nxt;
                }
                node.next = to_join;
                to_join = node;
            } else {
                prev = node;
            }
            cur = nxt;
        }
        self.workers_mutex.unlock();

        var j = to_join;
        while (j) |node| {
            const nxt = node.next;
            if (node.thread) |t| t.join();
            self.allocator.destroy(node);
            j = nxt;
        }
    }

    fn acceptLoop(self: *ServerHandle) void {
        while (!self.stop_requested.load(.acquire)) {
            const conn = self.server.accept() catch {
                if (self.stop_requested.load(.acquire)) return;
                std.time.sleep(1 * std.time.ns_per_ms);
                continue;
            };
            if (self.stop_requested.load(.acquire)) {
                conn.stream.close();
                return;
            }

            self.sweepCompletedWorkers();

            const max_conn = @max(@as(usize, 1), self.config.max_concurrent_connections);
            if (self.active_connections.load(.acquire) >= max_conn) {
                configureSocketTimeouts(conn.stream, 1, 1);
                var err_arena = std.heap.ArenaAllocator.init(self.allocator);
                sendJsonError(
                    err_arena.allocator(),
                    conn.stream,
                    503,
                    "Service Unavailable",
                    "server reached max_concurrent_connections",
                    "server_error",
                    "server_overloaded",
                );
                err_arena.deinit();
                conn.stream.close();
                continue;
            }

            configureSocketTimeouts(conn.stream, self.config.read_timeout_sec, self.config.write_timeout_sec);

            const node = self.allocator.create(WorkerNode) catch {
                conn.stream.close();
                continue;
            };
            node.* = .{
                .handle = self,
                .stream = conn.stream,
            };

            _ = self.active_connections.fetchAdd(1, .acq_rel);
            self.workers_mutex.lock();
            node.next = self.workers_head;
            self.workers_head = node;
            const spawned = std.Thread.spawn(.{}, workerEntry, .{node});
            if (spawned) |t| {
                node.thread = t;
                self.workers_mutex.unlock();
            } else |_| {
                // Remove failed node from list head and release slot cleanly.
                self.workers_head = node.next;
                self.workers_mutex.unlock();
                _ = self.active_connections.fetchSub(1, .acq_rel);
                conn.stream.close();
                self.allocator.destroy(node);
            }
        }
    }

    fn workerEntry(node: *WorkerNode) void {
        defer node.done.store(true, .release);
        defer _ = node.handle.active_connections.fetchSub(1, .acq_rel);
        defer node.stream.close();
        node.handle.handleConnection(node.stream);
    }

    fn handleConnection(self: *ServerHandle, stream: std.net.Stream) void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const req = readHttpRequest(aa, stream, self.config.max_header_bytes, self.config.max_body_bytes) catch |err| {
            switch (err) {
                error.EmptyConnection => return,
                error.RequestTimeout => sendJsonError(aa, stream, 408, "Request Timeout", "request read timed out", "invalid_request_error", "request_timeout"),
                error.PayloadTooLarge => sendJsonError(aa, stream, 413, "Payload Too Large", "request body exceeds max_body_bytes", "invalid_request_error", "payload_too_large"),
                error.HeaderTooLarge => sendJsonError(aa, stream, 431, "Request Header Fields Too Large", "HTTP headers exceed limit", "invalid_request_error", "header_too_large"),
                else => sendJsonError(aa, stream, 400, "Bad Request", "malformed HTTP request", "invalid_request_error", "bad_request"),
            }
            return;
        };

        const path = stripQuery(req.target);

        if (std.mem.eql(u8, path, "/health")) {
            if (!std.mem.eql(u8, req.method, "GET")) {
                sendMethodNotAllowed(aa, stream);
                return;
            }
            self.handleHealth(aa, stream);
        } else if (std.mem.eql(u8, path, "/v1/models")) {
            if (!std.mem.eql(u8, req.method, "GET")) {
                sendMethodNotAllowed(aa, stream);
                return;
            }
            self.handleModels(aa, stream);
        } else if (std.mem.eql(u8, path, "/v1/completions")) {
            if (!std.mem.eql(u8, req.method, "POST")) {
                sendMethodNotAllowed(aa, stream);
                return;
            }
            self.handleCompletions(aa, stream, req.body);
        } else if (std.mem.eql(u8, path, "/v1/chat/completions")) {
            if (!std.mem.eql(u8, req.method, "POST")) {
                sendMethodNotAllowed(aa, stream);
                return;
            }
            self.handleChatCompletions(aa, stream, req.body);
        } else {
            sendJsonError(aa, stream, 404, "Not Found", "endpoint not found", "invalid_request_error", "not_found");
        }
    }

    fn handleHealth(self: *ServerHandle, aa: std.mem.Allocator, stream: std.net.Stream) void {
        const info: HealthInfo = if (self.backend.healthFn) |f| f(self.backend.ctx) else .{};
        var body = std.ArrayList(u8).init(aa);
        const w = body.writer();
        w.writeAll("{\"status\":") catch return;
        writeJsonString(w, info.status) catch return;
        w.writeAll(",\"engine\":\"zeller\",\"model\":") catch return;
        writeJsonString(w, self.backend.model_id) catch return;
        w.print(",\"vocab_size\":{d},\"zero_python\":true", .{self.tokenizer.vocabSize()}) catch return;
        if (info.detail) |d| {
            w.writeAll(",\"detail\":") catch return;
            writeJsonString(w, d) catch return;
        }
        w.writeByte('}') catch return;

        if (info.ok) {
            sendHttpResponse(stream, 200, "OK", "application/json", body.items);
        } else {
            sendHttpResponse(stream, 503, "Service Unavailable", "application/json", body.items);
        }
    }

    fn handleModels(self: *ServerHandle, aa: std.mem.Allocator, stream: std.net.Stream) void {
        var body = std.ArrayList(u8).init(aa);
        const w = body.writer();
        w.writeAll("{\"object\":\"list\",\"data\":[{\"id\":") catch return;
        writeJsonString(w, self.backend.model_id) catch return;
        w.writeAll(",\"object\":\"model\",\"created\":0,\"owned_by\":\"osailabs\"}]}") catch return;
        sendHttpResponse(stream, 200, "OK", "application/json", body.items);
    }

    fn handleCompletions(self: *ServerHandle, aa: std.mem.Allocator, stream: std.net.Stream, raw_body: []const u8) void {
        const parsed = std.json.parseFromSlice(std.json.Value, aa, raw_body, .{}) catch {
            sendJsonError(aa, stream, 400, "Bad Request", "invalid JSON body", "invalid_request_error", "invalid_json");
            return;
        };
        if (parsed.value != .object) {
            sendJsonError(aa, stream, 400, "Bad Request", "JSON body must be an object", "invalid_request_error", "invalid_json");
            return;
        }
        const obj = parsed.value.object;

        const params = parseSamplingParams(aa, obj, self.tokenizer) catch |err| {
            sendJsonError(aa, stream, 400, "Bad Request", paramErrorMessage(err), "invalid_request_error", "invalid_parameter");
            return;
        };

        const prompt_val = obj.get("prompt") orelse {
            sendJsonError(aa, stream, 400, "Bad Request", "missing required field: prompt", "invalid_request_error", "missing_prompt");
            return;
        };

        const prompts = self.parsePrompts(aa, prompt_val) catch |err| {
            sendJsonError(aa, stream, 400, "Bad Request", paramErrorMessage(err), "invalid_request_error", "invalid_prompt");
            return;
        };

        const req_id = self.req_counter.fetchAdd(1, .monotonic);
        const created: i64 = @max(@as(i64, 0), std.time.timestamp());

        var total_prompt_tokens: usize = 0;
        var total_completion_tokens: usize = 0;
        var prefill_ms_sum: f64 = 0.0;
        var decode_ms_sum: f64 = 0.0;
        var prefill_tps_sum: f64 = 0.0;
        var decode_tps_sum: f64 = 0.0;

        var body = std.ArrayList(u8).init(aa);
        const w = body.writer();
        w.print("{{\"id\":\"cmpl-zeller-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{ req_id, created }) catch return;
        writeJsonString(w, self.backend.model_id) catch return;
        w.writeAll(",\"choices\":[") catch return;

        var choice_index: usize = 0;
        for (prompts) |p_tokens| {
            total_prompt_tokens += p_tokens.len;
            const gen_req = GenerateRequest{
                .prompt_tokens = p_tokens,
                .max_tokens = params.max_tokens,
                .temperature = params.temperature,
                .top_k = params.top_k,
                .top_p = params.top_p,
                .n = params.n,
                .seed = params.seed,
                .stop_token_ids = params.stop_token_ids,
            };

            const resp = blk: {
                self.backend_mutex.lock();
                defer self.backend_mutex.unlock();
                break :blk self.backend.generateFn(self.backend.ctx, aa, gen_req) catch |err| {
                    sendBackendError(aa, stream, err);
                    return;
                };
            };

            prefill_ms_sum += finiteOrZero(resp.prefill_ms);
            decode_ms_sum += finiteOrZero(resp.decode_ms);
            prefill_tps_sum += finiteOrZero(resp.prefill_tok_per_s);
            decode_tps_sum += finiteOrZero(resp.decode_tok_per_s);

            for (resp.choices) |ch| {
                const tc = truncateChoiceAtStop(aa, self.tokenizer, ch, params.stop_strings) catch {
                    sendJsonError(aa, stream, 500, "Internal Server Error", "failed to decode output tokens", "server_error", "decode_error");
                    return;
                };
                total_completion_tokens += tc.tokens.len;

                if (choice_index > 0) w.writeByte(',') catch return;
                w.print("{{\"index\":{d},\"text\":", .{choice_index}) catch return;
                writeJsonString(w, tc.text) catch return;
                w.writeAll(",\"logprobs\":") catch return;
                if (params.include_logprobs and ch.logprobs.len > 0) {
                    self.writeCompletionLogprobs(aa, w, tc.tokens, tc.logprobs) catch {
                        w.writeAll("null") catch return;
                    };
                } else {
                    w.writeAll("null") catch return;
                }
                w.writeAll(",\"finish_reason\":") catch return;
                writeJsonString(w, tc.finish_reason) catch return;
                w.writeByte('}') catch return;
                choice_index += 1;
            }
        }

        const n_prompts_f: f64 = @floatFromInt(@max(@as(usize, 1), prompts.len));
        w.print(
            "],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"sampling\":{{\"temperature\":{d:.4},\"top_p\":{d:.4},\"top_k\":{d},\"top_k_clamped\":{}}},\"timings\":{{\"prefill_ms\":{d:.4},\"decode_ms\":{d:.4},\"prefill_tok_per_s\":{d:.2},\"decode_tok_per_s\":{d:.2}}}}}",
            .{
                total_prompt_tokens,
                total_completion_tokens,
                total_prompt_tokens + total_completion_tokens,
                params.temperature,
                params.top_p,
                params.top_k,
                params.top_k_clamped,
                prefill_ms_sum,
                decode_ms_sum,
                prefill_tps_sum / n_prompts_f,
                decode_tps_sum / n_prompts_f,
            },
        ) catch return;

        sendHttpResponse(stream, 200, "OK", "application/json", body.items);
    }

    fn handleChatCompletions(self: *ServerHandle, aa: std.mem.Allocator, stream: std.net.Stream, raw_body: []const u8) void {
        const parsed = std.json.parseFromSlice(std.json.Value, aa, raw_body, .{}) catch {
            sendJsonError(aa, stream, 400, "Bad Request", "invalid JSON body", "invalid_request_error", "invalid_json");
            return;
        };
        if (parsed.value != .object) {
            sendJsonError(aa, stream, 400, "Bad Request", "JSON body must be an object", "invalid_request_error", "invalid_json");
            return;
        }
        const obj = parsed.value.object;

        const params = parseSamplingParams(aa, obj, self.tokenizer) catch |err| {
            sendJsonError(aa, stream, 400, "Bad Request", paramErrorMessage(err), "invalid_request_error", "invalid_parameter");
            return;
        };

        const msgs_val = obj.get("messages") orelse {
            sendJsonError(aa, stream, 400, "Bad Request", "missing required field: messages", "invalid_request_error", "missing_messages");
            return;
        };
        const messages = parseChatMessagesJson(aa, msgs_val) catch |err| {
            sendJsonError(aa, stream, 400, "Bad Request", paramErrorMessage(err), "invalid_request_error", "invalid_messages");
            return;
        };

        const formatted = self.tokenizer.formatChatMessages(aa, messages) catch {
            sendJsonError(aa, stream, 500, "Internal Server Error", "failed to format chat messages", "server_error", "chat_format_error");
            return;
        };
        const prompt_tokens = self.tokenizer.encode(aa, formatted, true) catch {
            sendJsonError(aa, stream, 500, "Internal Server Error", "failed to tokenize prompt", "server_error", "tokenize_error");
            return;
        };

        const gen_req = GenerateRequest{
            .prompt_tokens = prompt_tokens,
            .max_tokens = params.max_tokens,
            .temperature = params.temperature,
            .top_k = params.top_k,
            .top_p = params.top_p,
            .n = params.n,
            .seed = params.seed,
            .stop_token_ids = params.stop_token_ids,
        };

        const resp = blk: {
            self.backend_mutex.lock();
            defer self.backend_mutex.unlock();
            break :blk self.backend.generateFn(self.backend.ctx, aa, gen_req) catch |err| {
                sendBackendError(aa, stream, err);
                return;
            };
        };

        const req_id = self.req_counter.fetchAdd(1, .monotonic);
        const created: i64 = @max(@as(i64, 0), std.time.timestamp());

        var body = std.ArrayList(u8).init(aa);
        const w = body.writer();
        w.print("{{\"id\":\"chatcmpl-zeller-{d}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{ req_id, created }) catch return;
        writeJsonString(w, self.backend.model_id) catch return;
        w.writeAll(",\"choices\":[") catch return;

        var total_completion_tokens: usize = 0;
        for (resp.choices, 0..) |ch, idx| {
            const tc = truncateChoiceAtStop(aa, self.tokenizer, ch, params.stop_strings) catch {
                sendJsonError(aa, stream, 500, "Internal Server Error", "failed to decode output tokens", "server_error", "decode_error");
                return;
            };
            total_completion_tokens += tc.tokens.len;

            if (idx > 0) w.writeByte(',') catch return;
            w.print("{{\"index\":{d},\"message\":{{\"role\":\"assistant\",\"content\":", .{idx}) catch return;
            writeJsonString(w, tc.text) catch return;
            w.writeAll("},\"logprobs\":") catch return;
            if (params.include_logprobs and ch.logprobs.len > 0) {
                self.writeChatLogprobs(aa, w, tc.tokens, tc.logprobs) catch {
                    w.writeAll("null") catch return;
                };
            } else {
                w.writeAll("null") catch return;
            }
            w.writeAll(",\"finish_reason\":") catch return;
            writeJsonString(w, tc.finish_reason) catch return;
            w.writeByte('}') catch return;
        }

        w.print(
            "],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"sampling\":{{\"temperature\":{d:.4},\"top_p\":{d:.4},\"top_k\":{d},\"top_k_clamped\":{}}},\"timings\":{{\"prefill_ms\":{d:.4},\"decode_ms\":{d:.4},\"prefill_tok_per_s\":{d:.2},\"decode_tok_per_s\":{d:.2}}}}}",
            .{
                prompt_tokens.len,
                total_completion_tokens,
                prompt_tokens.len + total_completion_tokens,
                params.temperature,
                params.top_p,
                params.top_k,
                params.top_k_clamped,
                finiteOrZero(resp.prefill_ms),
                finiteOrZero(resp.decode_ms),
                finiteOrZero(resp.prefill_tok_per_s),
                finiteOrZero(resp.decode_tok_per_s),
            },
        ) catch return;

        sendHttpResponse(stream, 200, "OK", "application/json", body.items);
    }

    fn parsePrompts(self: *const ServerHandle, aa: std.mem.Allocator, val: std.json.Value) ![][]const u32 {
        switch (val) {
            .string => |s| {
                const toks = try self.tokenizer.encode(aa, s, true);
                const batch = try aa.alloc([]const u32, 1);
                batch[0] = toks;
                return batch;
            },
            .array => |arr| {
                if (arr.items.len == 0) return error.InvalidPrompt;
                const first = arr.items[0];
                switch (first) {
                    .string => {
                        const batch = try aa.alloc([]const u32, arr.items.len);
                        for (arr.items, 0..) |item, i| {
                            if (item != .string) return error.InvalidPrompt;
                            batch[i] = try self.tokenizer.encode(aa, item.string, true);
                        }
                        return batch;
                    },
                    .integer => {
                        const toks = try parseTokenIdArray(aa, arr.items, self.tokenizer.vocabSize());
                        const batch = try aa.alloc([]const u32, 1);
                        batch[0] = toks;
                        return batch;
                    },
                    .array => {
                        const batch = try aa.alloc([]const u32, arr.items.len);
                        for (arr.items, 0..) |item, i| {
                            if (item != .array) return error.InvalidPrompt;
                            batch[i] = try parseTokenIdArray(aa, item.array.items, self.tokenizer.vocabSize());
                        }
                        return batch;
                    },
                    else => return error.InvalidPrompt,
                }
            },
            else => return error.InvalidPrompt,
        }
    }

    fn writeCompletionLogprobs(self: *const ServerHandle, aa: std.mem.Allocator, w: anytype, tokens: []const u32, logprobs: []const f32) !void {
        const count = @min(tokens.len, logprobs.len);
        try w.writeAll("{\"tokens\":[");
        var offsets = try aa.alloc(usize, count);
        var cur_off: usize = 0;
        for (tokens[0..count], 0..) |tid, i| {
            if (i > 0) try w.writeByte(',');
            const piece = try self.tokenizer.decode(aa, &.{tid}, false);
            offsets[i] = cur_off;
            cur_off += sanitizedUtf8Len(piece);
            try writeJsonString(w, piece);
        }
        try w.writeAll("],\"token_logprobs\":[");
        for (logprobs[0..count], 0..) |lp, i| {
            if (i > 0) try w.writeByte(',');
            if (std.math.isFinite(lp)) {
                try w.print("{d:.6}", .{lp});
            } else {
                try w.writeAll("null");
            }
        }
        try w.writeAll("],\"text_offset\":[");
        for (offsets, 0..) |off, i| {
            if (i > 0) try w.writeByte(',');
            try w.print("{d}", .{off});
        }
        try w.writeAll("]}");
    }

    fn writeChatLogprobs(self: *const ServerHandle, aa: std.mem.Allocator, w: anytype, tokens: []const u32, logprobs: []const f32) !void {
        const count = @min(tokens.len, logprobs.len);
        try w.writeAll("{\"content\":[");
        for (tokens[0..count], 0..) |tid, i| {
            if (i > 0) try w.writeByte(',');
            const piece = try self.tokenizer.decode(aa, &.{tid}, false);
            try w.writeAll("{\"token\":");
            try writeJsonString(w, piece);
            try w.writeAll(",\"logprob\":");
            if (std.math.isFinite(logprobs[i])) {
                try w.print("{d:.6}", .{logprobs[i]});
            } else {
                try w.writeAll("null");
            }
            try w.writeByte('}');
        }
        try w.writeAll("]}");
    }
};

pub fn serve(
    allocator: std.mem.Allocator,
    config: ServerConfig,
    tokenizer: anytype,
    backend: Backend,
) !void {
    const handle = try ServerHandle.start(allocator, config, tokenizer, backend);
    defer handle.stop();
    if (handle.accept_thread) |t| {
        t.join();
        handle.accept_thread = null;
    }
}

// ---------------------------------------------------------------------------
// Request parameter parsing
// ---------------------------------------------------------------------------

const SamplingParams = struct {
    max_tokens: usize = 128,
    temperature: f32 = 0.0,
    top_k: i32 = MAX_TOP_K,
    top_k_clamped: bool = false,
    top_p: f32 = 1.0,
    n: usize = 1,
    seed: u64 = 42,
    include_logprobs: bool = false,
    stop_strings: []const []const u8 = &.{},
    stop_token_ids: []const u32 = &.{},
};

fn paramErrorMessage(err: anyerror) []const u8 {
    return switch (err) {
        error.StreamUnsupported => "streaming responses (stream=true) are not supported",
        error.InvalidMaxTokens => "max_tokens must be an integer in 0..1048576",
        error.InvalidTemperature => "temperature must be a finite number >= 0",
        error.InvalidTopP => "top_p must be a finite number in (0, 1]",
        error.InvalidTopK => "top_k must be a valid integer",
        error.InvalidN => "n must be an integer in 1..32",
        error.InvalidSeed => "seed must be a non-negative integer",
        error.InvalidStop => "stop must be a string or array of strings",
        error.InvalidPrompt => "prompt must be a string, non-empty array of strings, or array of token IDs",
        error.TokenOutOfRange => "prompt token ID is out of range for tokenizer vocabulary",
        error.InvalidMessages => "messages must be a non-empty array of {role, content} objects",
        else => "invalid request parameter",
    };
}

fn parseTokenIdArray(aa: std.mem.Allocator, items: []const std.json.Value, vocab_size: usize) ![]u32 {
    if (items.len == 0) return error.InvalidPrompt;
    const out = try aa.alloc(u32, items.len);
    for (items, 0..) |item, i| {
        if (item != .integer) return error.InvalidPrompt;
        if (item.integer < 0 or item.integer > std.math.maxInt(u32)) return error.TokenOutOfRange;
        const tid: u32 = @intCast(item.integer);
        if (vocab_size > 0 and tid >= vocab_size) return error.TokenOutOfRange;
        out[i] = tid;
    }
    return out;
}

fn jsonValueToF64(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidNumber,
    };
}

fn parseSamplingParams(aa: std.mem.Allocator, obj: std.json.ObjectMap, tokenizer: Tokenizer) !SamplingParams {
    var p = SamplingParams{};

    if (obj.get("stream")) |v| {
        if (v == .bool and v.bool) return error.StreamUnsupported;
    }

    if (obj.get("max_tokens") orelse obj.get("max_completion_tokens")) |v| {
        if (v != .null) {
            if (v != .integer or v.integer < 0 or v.integer > MAX_TOKENS_LIMIT) return error.InvalidMaxTokens;
            p.max_tokens = @intCast(v.integer);
        }
    }

    if (obj.get("temperature")) |v| {
        if (v != .null) {
            const f = jsonValueToF64(v) catch return error.InvalidTemperature;
            if (!std.math.isFinite(f) or f < 0.0) return error.InvalidTemperature;
            p.temperature = @floatCast(f);
        }
    }

    if (obj.get("top_p")) |v| {
        if (v != .null) {
            const f = jsonValueToF64(v) catch return error.InvalidTopP;
            if (!std.math.isFinite(f) or f <= 0.0 or f > 1.0) return error.InvalidTopP;
            p.top_p = @floatCast(f);
        }
    }

    if (obj.get("top_k")) |v| {
        if (v != .null) {
            if (v != .integer or v.integer < std.math.minInt(i32) or v.integer > std.math.maxInt(i32)) return error.InvalidTopK;
            const raw_k: i32 = @intCast(v.integer);
            if (raw_k <= 0 or raw_k > MAX_TOP_K) {
                p.top_k = MAX_TOP_K;
                p.top_k_clamped = true;
            } else {
                p.top_k = raw_k;
            }
        }
    }

    if (obj.get("n")) |v| {
        if (v != .null) {
            if (v != .integer or v.integer < 1 or v.integer > MAX_SAMPLES_PER_REQUEST) return error.InvalidN;
            p.n = @intCast(v.integer);
        }
    }

    if (obj.get("seed")) |v| {
        if (v != .null) {
            if (v != .integer or v.integer < 0) return error.InvalidSeed;
            p.seed = @intCast(v.integer);
        }
    }

    if (obj.get("logprobs")) |v| {
        switch (v) {
            .null => p.include_logprobs = false,
            .bool => |b| p.include_logprobs = b,
            .integer => |i| p.include_logprobs = (i > 0),
            else => {},
        }
    }

    var stop_strings: std.ArrayListUnmanaged([]const u8) = .{};
    var stop_ids: std.ArrayListUnmanaged(u32) = .{};
    if (tokenizer.eosTokenId()) |eos| {
        try stop_ids.append(aa, eos);
    }

    if (obj.get("stop")) |v| {
        switch (v) {
            .null => {},
            .string => |s| {
                if (s.len > 0) {
                    try stop_strings.append(aa, s);
                    if (tokenizer.encode(aa, s, true)) |enc| {
                        if (enc.len == 1) try appendUniqueU32(aa, &stop_ids, enc[0]);
                    } else |_| {}
                }
            },
            .array => |arr| {
                for (arr.items) |item| {
                    if (item != .string) return error.InvalidStop;
                    if (item.string.len == 0) continue;
                    try stop_strings.append(aa, item.string);
                    if (tokenizer.encode(aa, item.string, true)) |enc| {
                        if (enc.len == 1) try appendUniqueU32(aa, &stop_ids, enc[0]);
                    } else |_| {}
                }
            },
            else => return error.InvalidStop,
        }
    }

    p.stop_strings = try stop_strings.toOwnedSlice(aa);
    p.stop_token_ids = try stop_ids.toOwnedSlice(aa);
    return p;
}

fn appendUniqueU32(aa: std.mem.Allocator, list: *std.ArrayListUnmanaged(u32), val: u32) !void {
    for (list.items) |x| {
        if (x == val) return;
    }
    try list.append(aa, val);
}

fn parseChatMessagesJson(aa: std.mem.Allocator, val: std.json.Value) ![]ChatMessage {
    if (val != .array or val.array.items.len == 0) return error.InvalidMessages;
    const out = try aa.alloc(ChatMessage, val.array.items.len);
    for (val.array.items, 0..) |item, i| {
        if (item != .object) return error.InvalidMessages;
        const mobj = item.object;
        const role_v = mobj.get("role") orelse return error.InvalidMessages;
        if (role_v != .string) return error.InvalidMessages;
        const content_v = mobj.get("content") orelse return error.InvalidMessages;

        const content: []const u8 = switch (content_v) {
            .string => |s| s,
            .null => "",
            .array => |parts| blk: {
                var buf = std.ArrayList(u8).init(aa);
                for (parts.items) |part| {
                    if (part != .object) continue;
                    const tv = part.object.get("text") orelse continue;
                    if (tv == .string) try buf.appendSlice(tv.string);
                }
                break :blk try buf.toOwnedSlice();
            },
            else => return error.InvalidMessages,
        };
        out[i] = .{ .role = role_v.string, .content = content };
    }
    return out;
}

const StopResult = struct {
    text: []const u8,
    hit_stop: bool,
};

fn applyStopSequences(text: []const u8, stop_strings: []const []const u8) StopResult {
    var earliest: ?usize = null;
    for (stop_strings) |stop| {
        if (stop.len == 0) continue;
        if (std.mem.indexOf(u8, text, stop)) |idx| {
            if (earliest == null or idx < earliest.?) {
                earliest = idx;
            }
        }
    }
    if (earliest) |idx| {
        return .{ .text = text[0..idx], .hit_stop = true };
    }
    return .{ .text = text, .hit_stop = false };
}

const TruncatedChoice = struct {
    text: []const u8,
    tokens: []const u32,
    logprobs: []const f32,
    finish_reason: []const u8,
    hit_stop: bool,
};

fn truncateChoiceAtStop(
    aa: std.mem.Allocator,
    tokenizer: Tokenizer,
    ch: ChoiceResult,
    stop_strings: []const []const u8,
) !TruncatedChoice {
    const raw_text = try tokenizer.decode(aa, ch.tokens, true);
    const stopped = applyStopSequences(raw_text, stop_strings);
    if (!stopped.hit_stop) {
        return .{
            .text = raw_text,
            .tokens = ch.tokens,
            .logprobs = ch.logprobs,
            .finish_reason = ch.finish_reason,
            .hit_stop = false,
        };
    }

    const stop_idx = stopped.text.len;
    var keep_tokens: usize = 0;

    if (stop_idx > 0 and ch.tokens.len > 0) {
        var joined = std.ArrayList(u8).init(aa);
        defer joined.deinit();
        const starts = try aa.alloc(usize, ch.tokens.len);
        defer aa.free(starts);
        const ends = try aa.alloc(usize, ch.tokens.len);
        defer aa.free(ends);

        for (ch.tokens, 0..) |tid, i| {
            const piece = try tokenizer.decode(aa, &.{tid}, true);
            starts[i] = joined.items.len;
            try joined.appendSlice(piece);
            ends[i] = joined.items.len;
        }

        if (std.mem.eql(u8, joined.items, raw_text)) {
            for (starts, ends) |st_off, end_off| {
                // Keep only tokens completed at or before stop_idx; never leak a token
                // that spans across the stop boundary or a zero-width token at stop_idx.
                if (end_off < stop_idx or (end_off == stop_idx and st_off < end_off)) {
                    keep_tokens += 1;
                } else {
                    break;
                }
            }
        } else {
            for (1..ch.tokens.len + 1) |k| {
                const pref = try tokenizer.decode(aa, ch.tokens[0..k], true);
                if (pref.len <= stop_idx and std.mem.startsWith(u8, stopped.text, pref)) {
                    if (pref.len > 0 or keep_tokens > 0) keep_tokens = k;
                } else {
                    break;
                }
            }
        }
    }

    const keep_lp = @min(keep_tokens, ch.logprobs.len);
    return .{
        .text = stopped.text,
        .tokens = ch.tokens[0..keep_tokens],
        .logprobs = ch.logprobs[0..keep_lp],
        .finish_reason = "stop",
        .hit_stop = true,
    };
}

fn sendBackendError(aa: std.mem.Allocator, stream: std.net.Stream, err: anyerror) void {
    switch (err) {
        error.SequenceExceedsMaxSeq => sendJsonError(aa, stream, 400, "Bad Request", "prompt exceeds model max_seq context length", "invalid_request_error", "context_length_exceeded"),
        error.InvalidPrompt, error.InvalidPromptLength => sendJsonError(aa, stream, 400, "Bad Request", "invalid prompt", "invalid_request_error", "invalid_prompt"),
        error.EmptyPrompt => sendJsonError(aa, stream, 400, "Bad Request", "prompt must not be empty", "invalid_request_error", "empty_prompt"),
        error.InvalidRequest => sendJsonError(aa, stream, 400, "Bad Request", "invalid request", "invalid_request_error", "invalid_request"),
        error.TokenOutOfRange => sendJsonError(aa, stream, 400, "Bad Request", "token ID out of range", "invalid_request_error", "token_out_of_range"),
        else => {
            const msg = std.fmt.allocPrint(aa, "backend generation failed: {s}", .{@errorName(err)}) catch "backend generation failed";
            sendJsonError(aa, stream, 500, "Internal Server Error", msg, "server_error", "backend_error");
        },
    }
}

fn configureSocketTimeouts(stream: std.net.Stream, read_sec: u32, write_sec: u32) void {
    if (builtin.os.tag == .windows) {
        const r_ms: u32 = read_sec *| 1000;
        const w_ms: u32 = write_sec *| 1000;
        if (r_ms > 0) std.posix.setsockopt(stream.handle, std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, std.mem.asBytes(&r_ms)) catch {};
        if (w_ms > 0) std.posix.setsockopt(stream.handle, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&w_ms)) catch {};
    } else {
        if (read_sec > 0) {
            const rtv = std.posix.timeval{ .sec = @intCast(read_sec), .usec = 0 };
            std.posix.setsockopt(stream.handle, std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, std.mem.asBytes(&rtv)) catch {};
        }
        if (write_sec > 0) {
            const wtv = std.posix.timeval{ .sec = @intCast(write_sec), .usec = 0 };
            std.posix.setsockopt(stream.handle, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&wtv)) catch {};
        }
    }
}

inline fn readStreamOrTimeout(stream: std.net.Stream, buf: []u8) !usize {
    return stream.read(buf) catch |err| switch (err) {
        error.WouldBlock => error.RequestTimeout,
        else => error.BadRequest,
    };
}

inline fn finiteOrZero(v: f64) f64 {
    return if (std.math.isFinite(v)) v else 0.0;
}

// ---------------------------------------------------------------------------
// Raw HTTP/1.1 reader/writer (supports full Content-Length up to 16 MB + chunked)
// ---------------------------------------------------------------------------

const HttpRequest = struct {
    method: []const u8,
    target: []const u8,
    body: []const u8,
};

fn readHttpRequest(
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    max_header_bytes: usize,
    max_body_bytes: usize,
) !HttpRequest {
    var buf = std.ArrayList(u8).init(aa);
    var tmp: [4096]u8 = undefined;

    var header_end: ?usize = null;
    while (header_end == null) {
        const n = try readStreamOrTimeout(stream, &tmp);
        if (n == 0) {
            if (buf.items.len == 0) return error.EmptyConnection;
            return error.BadRequest;
        }
        if (buf.items.len + n > max_header_bytes + 4096) return error.HeaderTooLarge;
        try buf.appendSlice(tmp[0..n]);
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
            if (idx > max_header_bytes) return error.HeaderTooLarge;
            header_end = idx;
        }
    }

    const hend = header_end.?;
    const head = buf.items[0..hend];
    const body_prefix = buf.items[hend + 4 ..];

    var lines = std.mem.splitSequence(u8, head, "\r\n");
    const req_line = lines.next() orelse return error.BadRequest;
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return error.BadRequest;
    const target = parts.next() orelse return error.BadRequest;
    const version = parts.next() orelse return error.BadRequest;
    if (method.len == 0 or target.len == 0 or !std.mem.startsWith(u8, version, "HTTP/1.")) {
        return error.BadRequest;
    }

    var content_length: ?usize = null;
    var is_chunked = false;
    var expect_continue = false;

    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.BadRequest;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            const parsed_len = std.fmt.parseInt(usize, value, 10) catch return error.BadRequest;
            if (parsed_len > max_body_bytes) return error.PayloadTooLarge;
            content_length = parsed_len;
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            if (asciiContainsIgnoreCase(value, "chunked")) is_chunked = true;
        } else if (std.ascii.eqlIgnoreCase(name, "expect")) {
            if (std.ascii.eqlIgnoreCase(value, "100-continue")) expect_continue = true;
        }
    }

    if (expect_continue) {
        stream.writeAll("HTTP/1.1 100 Continue\r\n\r\n") catch {};
    }

    var body: []const u8 = "";
    if (is_chunked) {
        body = try readChunkedBody(aa, stream, body_prefix, max_body_bytes);
    } else if (content_length) |cl| {
        if (body_prefix.len >= cl) {
            body = body_prefix[0..cl];
        } else {
            const full = try aa.alloc(u8, cl);
            @memcpy(full[0..body_prefix.len], body_prefix);
            var got = body_prefix.len;
            while (got < cl) {
                const n = try readStreamOrTimeout(stream, full[got..cl]);
                if (n == 0) return error.BadRequest;
                got += n;
            }
            body = full;
        }
    }

    return .{
        .method = method,
        .target = target,
        .body = body,
    };
}

fn readChunkedBody(
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    prefix: []const u8,
    max_body_bytes: usize,
) ![]const u8 {
    var raw = std.ArrayList(u8).init(aa);
    try raw.appendSlice(prefix);
    var out = std.ArrayList(u8).init(aa);
    var tmp: [4096]u8 = undefined;
    var cursor: usize = 0;

    while (true) {
        const line_end = while (true) {
            if (std.mem.indexOfPos(u8, raw.items, cursor, "\r\n")) |idx| break idx;
            const n = try readStreamOrTimeout(stream, &tmp);
            if (n == 0) return error.BadRequest;
            try raw.appendSlice(tmp[0..n]);
        };
        const size_line_full = raw.items[cursor..line_end];
        const semi = std.mem.indexOfScalar(u8, size_line_full, ';') orelse size_line_full.len;
        const size_str = std.mem.trim(u8, size_line_full[0..semi], " \t");
        const chunk_len = std.fmt.parseInt(usize, size_str, 16) catch return error.BadRequest;
        cursor = line_end + 2;

        if (chunk_len == 0) {
            break;
        }
        if (out.items.len + chunk_len > max_body_bytes) return error.PayloadTooLarge;

        const need = cursor + chunk_len + 2;
        while (raw.items.len < need) {
            const n = try readStreamOrTimeout(stream, &tmp);
            if (n == 0) return error.BadRequest;
            try raw.appendSlice(tmp[0..n]);
        }
        try out.appendSlice(raw.items[cursor .. cursor + chunk_len]);
        if (!std.mem.eql(u8, raw.items[cursor + chunk_len .. need], "\r\n")) return error.BadRequest;
        cursor = need;
    }
    return out.items;
}

fn stripQuery(target: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, target, '?')) |q| return target[0..q];
    return target;
}

fn asciiContainsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

const utf8_replacement = "\xEF\xBF\xBD"; // U+FFFD

fn sanitizedUtf8Len(s: []const u8) usize {
    var total: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c < 0x80) {
            total += 1;
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(c) catch {
                total += utf8_replacement.len;
                i += 1;
                continue;
            };
            if (i + seq_len > s.len) {
                total += utf8_replacement.len;
                i += 1;
                continue;
            }
            _ = std.unicode.utf8Decode(s[i .. i + seq_len]) catch {
                total += utf8_replacement.len;
                i += 1;
                continue;
            };
            total += seq_len;
            i += seq_len;
        }
    }
    return total;
}

fn writeJsonString(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c < 0x80) {
            switch (c) {
                '"' => try w.writeAll("\\\""),
                '\\' => try w.writeAll("\\\\"),
                0x08 => try w.writeAll("\\b"),
                0x0C => try w.writeAll("\\f"),
                '\n' => try w.writeAll("\\n"),
                '\r' => try w.writeAll("\\r"),
                '\t' => try w.writeAll("\\t"),
                0x00...0x07, 0x0B, 0x0E...0x1F => try w.print("\\u{x:0>4}", .{c}),
                else => try w.writeByte(c),
            }
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(c) catch {
                try w.writeAll(utf8_replacement);
                i += 1;
                continue;
            };
            if (i + seq_len > s.len) {
                try w.writeAll(utf8_replacement);
                i += 1;
                continue;
            }
            _ = std.unicode.utf8Decode(s[i .. i + seq_len]) catch {
                try w.writeAll(utf8_replacement);
                i += 1;
                continue;
            };
            try w.writeAll(s[i .. i + seq_len]);
            i += seq_len;
        }
    }
    try w.writeByte('"');
}

fn sendHttpResponse(
    stream: std.net.Stream,
    status_code: u16,
    reason: []const u8,
    content_type: []const u8,
    body: []const u8,
) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status_code, reason, content_type, body.len },
    ) catch return;
    stream.writeAll(hdr) catch return;
    if (body.len > 0) {
        stream.writeAll(body) catch return;
    }
}

fn sendJsonError(
    aa: std.mem.Allocator,
    stream: std.net.Stream,
    status_code: u16,
    reason: []const u8,
    message: []const u8,
    err_type: []const u8,
    code: []const u8,
) void {
    var body = std.ArrayList(u8).init(aa);
    const w = body.writer();
    w.writeAll("{\"error\":{\"message\":") catch return;
    writeJsonString(w, message) catch return;
    w.writeAll(",\"type\":") catch return;
    writeJsonString(w, err_type) catch return;
    w.writeAll(",\"code\":") catch return;
    writeJsonString(w, code) catch return;
    w.writeAll("}}") catch return;
    sendHttpResponse(stream, status_code, reason, "application/json", body.items);
}

fn sendMethodNotAllowed(aa: std.mem.Allocator, stream: std.net.Stream) void {
    sendJsonError(aa, stream, 405, "Method Not Allowed", "method not allowed for endpoint", "invalid_request_error", "method_not_allowed");
}

// ---------------------------------------------------------------------------
// End-to-end hermetic loopback HTTP unit tests
// ---------------------------------------------------------------------------

const MockTok = struct {
    pub fn vocabSize(_: *const MockTok) usize {
        return 256;
    }
    pub fn eosTokenId(_: *const MockTok) ?u32 {
        return 255;
    }
    pub fn encode(_: *const MockTok, allocator: std.mem.Allocator, text: []const u8, _: bool) ![]u32 {
        const out = try allocator.alloc(u32, text.len);
        for (text, 0..) |b, i| out[i] = b;
        return out;
    }
    pub fn decode(_: *const MockTok, allocator: std.mem.Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var out = std.ArrayList(u8).init(allocator);
        errdefer out.deinit();
        for (ids) |id| {
            if (skip_special and id == 255) continue;
            if (id < 255) try out.append(@intCast(id));
        }
        return try out.toOwnedSlice();
    }
    pub fn formatChatMessages(_: *const MockTok, allocator: std.mem.Allocator, messages: []const ChatMessage) ![]u8 {
        var out = std.ArrayList(u8).init(allocator);
        errdefer out.deinit();
        for (messages) |m| {
            try out.writer().print("{s}: {s}\n", .{ m.role, m.content });
        }
        try out.appendSlice("assistant: ");
        return try out.toOwnedSlice();
    }
};

const MockBackend = struct {
    calls: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    last_n: usize = 0,
    last_prompt_len: usize = 0,

    fn generate(ctx: *anyopaque, allocator: std.mem.Allocator, req: GenerateRequest) !GenerateResponse {
        const self: *MockBackend = @ptrCast(@alignCast(ctx));
        _ = self.calls.fetchAdd(1, .monotonic);
        self.last_n = req.n;
        self.last_prompt_len = req.prompt_tokens.len;

        const choices = try allocator.alloc(ChoiceResult, req.n);
        for (choices, 0..) |*ch, i| {
            const reply = if (i == 0) "hello \"world\"\nSTOP_HERE tail" else "alt";
            const toks = try allocator.alloc(u32, reply.len);
            const lps = try allocator.alloc(f32, reply.len);
            for (reply, 0..) |b, j| {
                toks[j] = b;
                lps[j] = -0.1 * @as(f32, @floatFromInt(j + 1));
            }
            ch.* = .{
                .tokens = toks,
                .logprobs = lps,
                .finish_reason = "length",
            };
        }
        return .{
            .choices = choices,
            .prefill_ms = 1.5,
            .decode_ms = 4.25,
            .prefill_tok_per_s = 1234.5,
            .decode_tok_per_s = 567.8,
        };
    }

    fn health(_: *anyopaque) HealthInfo {
        return .{ .ok = true, .status = "ok" };
    }
};

const HttpTestResp = struct {
    status: u16,
    body: []u8,
};

fn sendLoopbackHttp(allocator: std.mem.Allocator, port: u16, method: []const u8, path: []const u8, body: ?[]const u8) !HttpTestResp {
    const addr = std.net.Address.initIp4(.{ 127, 0, 0, 1 }, port);
    const stream = try std.net.tcpConnectToAddress(addr);
    defer stream.close();

    var req = std.ArrayList(u8).init(allocator);
    defer req.deinit();
    const w = req.writer();
    if (body) |b| {
        try w.print(
            "{s} {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ method, path, b.len, b },
        );
    } else {
        try w.print(
            "{s} {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            .{ method, path },
        );
    }
    try stream.writeAll(req.items);

    const raw = try stream.reader().readAllAlloc(allocator, 4 * 1024 * 1024);
    defer allocator.free(raw);

    const sep = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.InvalidTestResponse;
    const head = raw[0..sep];
    const line_end = std.mem.indexOf(u8, head, "\r\n") orelse head.len;
    const status_line = head[0..line_end];
    var sp = std.mem.splitScalar(u8, status_line, ' ');
    _ = sp.next();
    const code_str = sp.next() orelse return error.InvalidTestResponse;
    const code = try std.fmt.parseInt(u16, code_str, 10);

    return .{
        .status = code,
        .body = try allocator.dupe(u8, raw[sep + 4 ..]),
    };
}

test "openai_http end-to-end loopback server (health, models, completions n=2, chat, errors)" {
    const alloc = std.testing.allocator;
    var mock_tok = MockTok{};
    var mock_backend = MockBackend{};

    const backend = Backend{
        .ctx = &mock_backend,
        .model_id = "OSAILABS/Inkling-2-3.6B",
        .generateFn = MockBackend.generate,
        .healthFn = MockBackend.health,
    };

    // Pass `&mock_tok` directly to verify zero-boilerplate `coerceTokenizer` / `fromBpe` path.
    const handle = try ServerHandle.start(alloc, .{ .host = "127.0.0.1", .port = 0 }, &mock_tok, backend);
    defer handle.stop();
    const port = handle.boundPort();
    try std.testing.expect(port != 0);

    // 1. GET /health
    {
        const r = try sendLoopbackHttp(alloc, port, "GET", "/health", null);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        try std.testing.expectEqualStrings("ok", o.get("status").?.string);
        try std.testing.expectEqualStrings("zeller", o.get("engine").?.string);
        try std.testing.expectEqualStrings("OSAILABS/Inkling-2-3.6B", o.get("model").?.string);
        try std.testing.expectEqual(@as(i64, 256), o.get("vocab_size").?.integer);
        try std.testing.expect(o.get("zero_python").?.bool);
    }

    // 2. GET /v1/models
    {
        const r = try sendLoopbackHttp(alloc, port, "GET", "/v1/models", null);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        try std.testing.expectEqualStrings("list", o.get("object").?.string);
        const first = o.get("data").?.array.items[0].object;
        try std.testing.expectEqualStrings("OSAILABS/Inkling-2-3.6B", first.get("id").?.string);
        try std.testing.expectEqualStrings("osailabs", first.get("owned_by").?.string);
    }

    // 3. POST /v1/completions with n=2, logprobs, stop sequence, and JSON escaping check
    {
        const payload =
            \\{"prompt":"hi","max_tokens":32,"temperature":0.7,"top_p":0.95,"top_k":40,"n":2,"seed":7,"logprobs":1,"stop":["STOP_HERE"]}
        ;
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/completions", payload);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        try std.testing.expectEqualStrings("text_completion", o.get("object").?.string);
        const choices = o.get("choices").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), choices.len);
        try std.testing.expectEqualStrings("hello \"world\"\n", choices[0].object.get("text").?.string);
        try std.testing.expectEqualStrings("stop", choices[0].object.get("finish_reason").?.string);
        try std.testing.expect(choices[0].object.get("logprobs").? == .object);
        try std.testing.expectEqualStrings("alt", choices[1].object.get("text").?.string);
        try std.testing.expectEqualStrings("length", choices[1].object.get("finish_reason").?.string);
        const usage = o.get("usage").?.object;
        try std.testing.expectEqual(@as(i64, 2), usage.get("prompt_tokens").?.integer);
        // Choice 0 ("hello \"world\"\nSTOP_HERE tail") truncated at byte 14 -> 14 tokens; Choice 1 ("alt") -> 3 tokens.
        try std.testing.expectEqual(@as(i64, 17), usage.get("completion_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, 19), usage.get("total_tokens").?.integer);
        const lp0 = choices[0].object.get("logprobs").?.object;
        try std.testing.expectEqual(@as(usize, 14), lp0.get("tokens").?.array.items.len);
        try std.testing.expectEqual(@as(usize, 14), lp0.get("token_logprobs").?.array.items.len);
        try std.testing.expectEqual(@as(usize, 14), lp0.get("text_offset").?.array.items.len);
        const sampling = o.get("sampling").?.object;
        try std.testing.expectEqual(@as(i64, 40), sampling.get("top_k").?.integer);
        try std.testing.expect(!sampling.get("top_k_clamped").?.bool);
        const timings = o.get("timings").?.object;
        try std.testing.expectApproxEqAbs(@as(f64, 1.5), timings.get("prefill_ms").?.float, 1e-3);
        try std.testing.expectApproxEqAbs(@as(f64, 4.25), timings.get("decode_ms").?.float, 1e-3);
        try std.testing.expectApproxEqAbs(@as(f64, 1234.5), timings.get("prefill_tok_per_s").?.float, 0.1);
        try std.testing.expectApproxEqAbs(@as(f64, 567.8), timings.get("decode_tok_per_s").?.float, 0.1);
    }

    // 4. POST /v1/completions with token ID array prompt
    {
        const payload = "{\"prompt\":[72,105],\"n\":1}";
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/completions", payload);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, 2), parsed.value.object.get("usage").?.object.get("prompt_tokens").?.integer);
    }

    // 5. POST /v1/chat/completions
    {
        const payload =
            \\{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"yo"}],"max_tokens":16,"stop":"STOP_HERE"}
        ;
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/chat/completions", payload);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        try std.testing.expectEqualStrings("chat.completion", o.get("object").?.string);
        const msg = o.get("choices").?.array.items[0].object.get("message").?.object;
        try std.testing.expectEqualStrings("assistant", msg.get("role").?.string);
        try std.testing.expectEqualStrings("hello \"world\"\n", msg.get("content").?.string);
        try std.testing.expect(o.get("timings").? == .object);
    }

    // 6. 404 Not Found
    {
        const r = try sendLoopbackHttp(alloc, port, "GET", "/v1/nonexistent", null);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 404), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        try std.testing.expect(parsed.value.object.get("error").? == .object);
    }

    // 7. 400 Bad Request for n > 32
    {
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/completions", "{\"prompt\":\"x\",\"n\":64}");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 400), r.status);
    }

    // 8. Multi-token stop matching first tokens trims text, tokens, logprobs, and completion_tokens to 0; top_k clamping reported.
    {
        const payload =
            \\{"prompt":"hi","max_tokens":16,"logprobs":1,"top_k":200,"stop":["hello \"world\""]}
        ;
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/completions", payload);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        const ch0 = o.get("choices").?.array.items[0].object;
        try std.testing.expectEqualStrings("", ch0.get("text").?.string);
        try std.testing.expectEqualStrings("stop", ch0.get("finish_reason").?.string);
        const lp0 = ch0.get("logprobs").?.object;
        try std.testing.expectEqual(@as(usize, 0), lp0.get("tokens").?.array.items.len);
        try std.testing.expectEqual(@as(usize, 0), lp0.get("token_logprobs").?.array.items.len);
        try std.testing.expectEqual(@as(i64, 0), o.get("usage").?.object.get("completion_tokens").?.integer);
        const sampling = o.get("sampling").?.object;
        try std.testing.expectEqual(@as(i64, MAX_TOP_K), sampling.get("top_k").?.integer);
        try std.testing.expect(sampling.get("top_k_clamped").?.bool);
    }
}

test "openai_http split UTF-8 JSON escaping, multi-token mid-token stop alignment, and HTTP 400 backend errors" {
    const alloc = std.testing.allocator;

    // 1. Direct writeJsonString validation with valid + invalid/incomplete UTF-8 sequences
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        const tricky = [_]u8{ 'a', 0xE2, 0x82, 'b', 0xFF, 0xF0, 0x9F, 0x98, 0x80, 0xC3 };
        try writeJsonString(buf.writer(), &tricky);
        try std.testing.expect(std.unicode.utf8ValidateSlice(buf.items));
        const parsed = try std.json.parseFromSlice([]const u8, alloc, buf.items, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("a\u{FFFD}\u{FFFD}b\u{FFFD}\u{1F600}\u{FFFD}", parsed.value);
    }

    // 2. Multi-token tokenizer with split UTF-8 tokens, mid-token stop, and backend 400 errors
    const PieceTok = struct {
        const pieces = [_][]const u8{
            "hi ", // 0
            &.{ 0xF0, 0x9F }, // 1 (first half of U+1F600)
            &.{ 0x98, 0x80 }, // 2 (second half of U+1F600)
            " foo", // 3
            "STOP", // 4
            "bar", // 5
            " preSTOPpost", // 6
        };
        pub fn vocabSize(_: *const @This()) usize {
            return pieces.len;
        }
        pub fn eosTokenId(_: *const @This()) ?u32 {
            return null;
        }
        pub fn encode(_: *const @This(), allocator: std.mem.Allocator, text: []const u8, _: bool) ![]u32 {
            if (text.len == 0) return try allocator.alloc(u32, 0);
            const out = try allocator.alloc(u32, 1);
            out[0] = 0;
            return out;
        }
        pub fn decode(_: *const @This(), allocator: std.mem.Allocator, ids: []const u32, _: bool) ![]u8 {
            var out = std.ArrayList(u8).init(allocator);
            errdefer out.deinit();
            for (ids) |id| {
                if (id < pieces.len) try out.appendSlice(pieces[id]);
            }
            return try out.toOwnedSlice();
        }
        pub fn formatChatMessages(_: *const @This(), allocator: std.mem.Allocator, _: []const ChatMessage) ![]u8 {
            return try allocator.dupe(u8, "chat");
        }
    };

    const EdgeBackend = struct {
        mode: enum { split_utf8, mid_token_stop, two_tok_start_stop, exceed_max_seq, empty_prompt } = .split_utf8,
        fn generate(ctx: *anyopaque, allocator: std.mem.Allocator, _: GenerateRequest) !GenerateResponse {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            switch (self.mode) {
                .exceed_max_seq => return error.SequenceExceedsMaxSeq,
                .empty_prompt => return error.EmptyPrompt,
                else => {},
            }
            const toks: []const u32 = switch (self.mode) {
                .split_utf8 => &.{ 0, 1 }, // trailing incomplete UTF-8 lead bytes
                .mid_token_stop => &.{ 0, 6, 5 }, // "hi " + " preSTOPpost" + "bar"
                .two_tok_start_stop => &.{ 3, 4, 5, 0 }, // " fooSTOPbarhi "
                else => unreachable,
            };
            const out_toks = try allocator.dupe(u32, toks);
            const out_lps = try allocator.alloc(f32, toks.len);
            for (out_lps, 0..) |*lp, i| lp.* = -0.25 * @as(f32, @floatFromInt(i + 1));
            const choices = try allocator.alloc(ChoiceResult, 1);
            choices[0] = .{ .tokens = out_toks, .logprobs = out_lps, .finish_reason = "length" };
            return .{
                .choices = choices,
                .prefill_ms = 0.5,
                .decode_ms = 1.0,
                .prefill_tok_per_s = 100.0,
                .decode_tok_per_s = 100.0,
            };
        }
    };

    var ptok = PieceTok{};
    var ebe = EdgeBackend{};
    const backend = Backend{
        .ctx = &ebe,
        .model_id = "edge-test",
        .generateFn = EdgeBackend.generate,
    };
    const handle = try ServerHandle.start(alloc, .{ .host = "127.0.0.1", .port = 0, .read_timeout_sec = 5, .write_timeout_sec = 5 }, &ptok, backend);
    defer handle.stop();
    const port = handle.boundPort();

    // (a) Incomplete UTF-8 bytes produce valid UTF-8 JSON with U+FFFD
    ebe.mode = .split_utf8;
    {
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/completions", "{\"prompt\":\"x\",\"logprobs\":1}");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.unicode.utf8ValidateSlice(r.body));
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        const ch0 = parsed.value.object.get("choices").?.array.items[0].object;
        try std.testing.expectEqualStrings("hi \u{FFFD}\u{FFFD}", ch0.get("text").?.string);
    }

    // (b) Stop inside a single token drops that spanning token from logprobs/usage (zero post-stop leak)
    ebe.mode = .mid_token_stop;
    {
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/completions", "{\"prompt\":\"x\",\"logprobs\":1,\"stop\":[\"STOP\"]}");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        const ch0 = o.get("choices").?.array.items[0].object;
        try std.testing.expectEqualStrings("hi  pre", ch0.get("text").?.string);
        try std.testing.expectEqualStrings("stop", ch0.get("finish_reason").?.string);
        try std.testing.expectEqual(@as(i64, 1), o.get("usage").?.object.get("completion_tokens").?.integer);
        try std.testing.expectEqual(@as(usize, 1), ch0.get("logprobs").?.object.get("tokens").?.array.items.len);
        try std.testing.expectEqualStrings("hi ", ch0.get("logprobs").?.object.get("tokens").?.array.items[0].string);
    }

    // (c) Two-token stop at start in /v1/chat/completions trims everything to 0
    ebe.mode = .two_tok_start_stop;
    {
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logprobs\":1,\"stop\":[\" fooSTOP\"]}");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        const ch0 = o.get("choices").?.array.items[0].object;
        try std.testing.expectEqualStrings("", ch0.get("message").?.object.get("content").?.string);
        try std.testing.expectEqualStrings("stop", ch0.get("finish_reason").?.string);
        try std.testing.expectEqual(@as(i64, 0), o.get("usage").?.object.get("completion_tokens").?.integer);
        try std.testing.expectEqual(@as(usize, 0), ch0.get("logprobs").?.object.get("content").?.array.items.len);
    }

    // (d) SequenceExceedsMaxSeq -> HTTP 400 (not 500)
    ebe.mode = .exceed_max_seq;
    {
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/completions", "{\"prompt\":\"too long\"}");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.body, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("context_length_exceeded", parsed.value.object.get("error").?.object.get("code").?.string);
    }

    // (e) EmptyPrompt -> HTTP 400 (not 500)
    ebe.mode = .empty_prompt;
    {
        const r = try sendLoopbackHttp(alloc, port, "POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"\"}]}");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 400), r.status);
    }
}
