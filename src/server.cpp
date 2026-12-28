#include "server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "json.h"
#include "talk.h"

namespace rowhide {
namespace {

constexpr size_t kMostHead = 64 << 10, kMostBody = 16 << 20;  // bytes
constexpr int kMostClients = 64, kSeconds = 30;  // that a client may take for the next bytes

// What is wrong with a request, for the one who sent it
struct Refusal {
  int code;
  std::string reason;
};

std::string lower(std::string_view text) {
  std::string to(text);
  for (char &c : to) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
  return to;
}

// A connection for one request and its answer
class Client {
 public:
  explicit Client(int file) : file_(file) {
    const timeval patience{kSeconds, 0};
    setsockopt(file_, SOL_SOCKET, SO_RCVTIMEO, &patience, sizeof(patience));
    setsockopt(file_, SOL_SOCKET, SO_SNDTIMEO, &patience, sizeof(patience));
  }
  ~Client() {
    // If we closed while something is unread, the other side might lose our answer.
    end();
    const timeval moment{1, 0};
    setsockopt(file_, SOL_SOCKET, SO_RCVTIMEO, &moment, sizeof(moment));
    char unread[16 << 10];
    size_t all = 0;
    for (ssize_t got = 1; got > 0 && all < kMostBody; all += static_cast<size_t>(std::max<ssize_t>(got, 0))) {
      got = recv(file_, unread, sizeof(unread), 0);
    }
    close(file_);
  }
  Client(const Client &) = delete;
  Client &operator=(const Client &) = delete;

  bool send(std::string_view text) {
    while (open_ && !text.empty()) {
      const ssize_t sent = ::send(file_, text.data(), text.size(), 0);
      if (sent < 0 && errno == EINTR) continue;
      open_ = sent > 0;
      if (open_) text.remove_prefix(static_cast<size_t>(sent));
    }
    return open_;
  }

  void reply(int code, const std::string &body) {
    const char *const meaning = code == 200 ? "OK" : code == 503 ? "Service Unavailable"
                                : code >= 500 ? "Internal Server Error" : "Bad Request";
    send("HTTP/1.1 " + std::to_string(code) + " " + meaning +
         "\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
         std::to_string(body.size()) + "\r\n\r\n" + body);
  }

  void end() { shutdown(file_, SHUT_WR); }  // nothing more comes from us

  // Whether somebody still waits for the answer
  bool waits() {
    char next = 0;
    const ssize_t got = recv(file_, &next, 1, MSG_PEEK | MSG_DONTWAIT);
    return open_ && (got > 0 || (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)));
  }

  // Adds what comes next to the text; false: nothing more.
  bool receive(std::string &to) {
    char piece[16 << 10];
    ssize_t got = 0;
    do {
      got = recv(file_, piece, sizeof(piece), 0);
    } while (got < 0 && errno == EINTR);
    if (got > 0) to.append(piece, static_cast<size_t>(got));
    return got > 0;
  }

 private:
  int file_;
  bool open_ = true;
};

struct Request {
  std::string method, path, body;
};

// Nothing if the client has gone.
std::optional<Request> receive(Client &client) {
  std::string all;
  size_t end = 0;
  while ((end = all.find("\r\n\r\n")) == std::string::npos) {
    if (all.size() > kMostHead) throw Refusal{431, "the head of the request is too long"};
    if (!client.receive(all)) return std::nullopt;
  }
  const std::string head = all.substr(0, end + 2);
  Request request;
  const size_t first = head.find(' '), second = head.find(' ', first + 1), line = head.find("\r\n");
  if (second == std::string::npos || second > line) throw Refusal{400, "this is not HTTP"};
  request.method = head.substr(0, first);
  request.path = head.substr(first + 1, second - first - 1);
  request.path = request.path.substr(0, request.path.find('?'));

  std::string host, type, length;
  bool in_pieces = false;
  for (size_t at = line + 2; at < head.size();) {
    const size_t stop = head.find("\r\n", at), colon = head.find(':', at);
    if (colon == std::string::npos || colon > stop) throw Refusal{400, "this is not HTTP"};
    const std::string name = lower(std::string_view(head).substr(at, colon - at));
    std::string value = head.substr(colon + 1, stop - colon - 1);
    value.erase(0, std::min(value.find_first_not_of(" \t"), value.size()));
    value.erase(value.find_last_not_of(" \t") + 1);
    if (name == "host") host = lower(value);
    if (name == "content-type") type = lower(value);
    if (name == "content-length") length = value;
    if (name == "transfer-encoding") in_pieces = true;
    at = stop + 2;
  }
  // A web page that somebody has open must not use the model. The browser would send the name of that
  // page as the host, or it would ask us first whether the page may send JSON, and get no permission.
  const std::string name = host.substr(0, host.find(':'));
  if (name != "localhost" && name != "127.0.0.1") {
    throw Refusal{403, "only for programs on this computer: use localhost or 127.0.0.1"};
  }
  if (request.method != "POST") return request;
  if (type.substr(0, type.find(';')) != "application/json") {
    throw Refusal{415, "the Content-Type has to be application/json"};
  }
  if (in_pieces || length.empty()) throw Refusal{411, "the request needs a Content-Length"};
  if (length.size() > 9 || length.find_first_not_of("0123456789") != std::string::npos) {
    throw Refusal{400, "the Content-Length is not a number, or too large"};
  }
  const size_t size = std::stoul(length);
  if (size > kMostBody) throw Refusal{413, "the request is too long"};
  request.body = all.substr(end + 4);
  if (lower(head).find("\r\nexpect: 100-continue") != std::string::npos) {
    client.send("HTTP/1.1 100 Continue\r\n\r\n");
  }
  while (request.body.size() < size) {
    if (!client.receive(request.body)) return std::nullopt;
  }
  request.body.resize(size);
  return request;
}

// What somebody wants to know
struct Wish {
  std::vector<Message> messages;
  Sampling sampling;
  int most = 0;  // tokens; 0: as many as fit
  std::vector<std::string> stops;
  bool stream = false, usage = false;
};

[[noreturn]] void refuse(const std::string &reason) { throw Refusal{400, reason}; }

double number_of(const Json &json, const std::string &name) {
  if (json.kind != Json::Kind::kNumber) refuse(name + " has to be a number");
  return json.number;
}

const std::string &text_of(const Json &json, const std::string &name) {
  if (json.kind != Json::Kind::kText) refuse(name + " has to be a text");
  return json.text;
}

std::string content_of(const Json &json) {
  if (json.kind != Json::Kind::kList) return text_of(json, "content");
  std::string all;
  for (const Json &part : json.list) {
    const Json *const type = part.find("type"), *const text = part.find("text");
    if (!type || type->text != "text" || !text) refuse("only text can be a part of a message");
    all += text_of(*text, "text");
  }
  return all;
}

Wish wish_of(const std::string &body, const Sampling &usual) {
  Json all;
  try {
    all = Json::parse(body);
  } catch (const std::runtime_error &error) {
    refuse(error.what());
  }
  if (all.kind != Json::Kind::kObject) refuse("the request has to be an object");
  const auto find = [&](const char *name) {
    const Json *found = all.find(name);
    return found && found->kind != Json::Kind::kNull ? found : nullptr;
  };
  const auto truth = [&](const Json *json, const std::string &name) {
    if (json && json->kind != Json::Kind::kBool) refuse(name + " has to be true or false");
    return json && json->truth;
  };

  // Better to say no than to give an answer that does not follow the request
  for (const auto &[name, neutral] : std::vector<std::pair<const char *, double>>{
           {"n", 1}, {"top_p", 1}, {"top_k", 0}, {"presence_penalty", 0}, {"frequency_penalty", 0},
           {"repeat_penalty", 1}, {"repetition_penalty", 1}}) {
    const Json *const found = find(name);
    if (found && number_of(*found, name) != neutral) {
      refuse(std::string(name) + " is not supported yet, except for " +
             std::to_string(static_cast<int>(neutral)));
    }
  }
  for (const char *name : {"tools", "functions", "logit_bias", "logprobs", "grammar", "json_schema"}) {
    const Json *const found = find(name);
    if (found && (found->truth || !found->list.empty() || !found->object.empty() || !found->text.empty())) {
      refuse(std::string(name) + " is not supported yet");
    }
  }
  if (const Json *format = find("response_format")) {
    const Json *const type = format->find("type");
    if (!type || type->text != "text") refuse("response_format is not supported yet, except for text");
  }

  Wish wish;
  const Json *const messages = find("messages");
  if (!messages || messages->list.empty()) refuse("messages has to be a list with at least one message");
  for (const Json &each : messages->list) {
    const Json *const role = each.find("role"), *const content = each.find("content");
    if (!role || !content) refuse("each message needs a role and a content");
    std::string name = text_of(*role, "role");
    if (name == "developer") name = "system";
    if (name != "system" && name != "user" && name != "assistant") {
      refuse("the role has to be system, user or assistant");
    }
    wish.messages.push_back({name, content_of(*content)});
  }
  if (wish.messages.back().role == "assistant") refuse("the last message has to be from the user");

  wish.sampling = usual;
  if (const Json *json = find("temperature")) wish.sampling.temperature = number_of(*json, "temperature");
  if (const Json *json = find("min_p")) wish.sampling.min_p = number_of(*json, "min_p");
  const auto whole = [&](const Json &json, const char *name, double least) {
    const double value = number_of(json, name);
    if (value != std::floor(value) || value < least || value > 9007199254740992.0) {
      refuse(std::string(name) + " has to be a whole number from " + std::to_string(static_cast<int>(least)));
    }
    return value;
  };
  if (const Json *json = find("seed")) {
    wish.sampling.seed = static_cast<uint64_t>(whole(*json, "seed", 0));
  } else {
    arc4random_buf(&wish.sampling.seed, sizeof(wish.sampling.seed));
  }
  for (const char *name : {"max_tokens", "max_completion_tokens"}) {
    if (const Json *json = find(name)) {
      wish.most = static_cast<int>(std::min(whole(*json, name, 1), 1e9));
    }
  }
  if (const Json *stop = find("stop")) {
    if (stop->kind == Json::Kind::kList) {
      for (const Json &each : stop->list) wish.stops.push_back(text_of(each, "stop"));
    } else {
      wish.stops.push_back(text_of(*stop, "stop"));
    }
    for (const std::string &each : wish.stops) {
      if (each.empty()) refuse("stop must not be empty");
    }
  }
  wish.stream = truth(find("stream"), "stream");
  if (const Json *options = find("stream_options")) {
    wish.usage = truth(options->find("include_usage"), "include_usage");
  }
  return wish;
}

// Makes whole characters of the pieces, and ends the text before a stop.
class Pieces {
 public:
  explicit Pieces(const std::vector<std::string> &stops) : stops_(stops) {}

  // What can go out now. Afterwards, stopped() may be true.
  std::string add(const std::string &piece) {
    waiting_ += piece;
    size_t end = std::string::npos;
    for (const std::string &stop : stops_) end = std::min(end, waiting_.find(stop));
    if (end != std::string::npos) {
      stopped_ = true;
      return take(end);
    }
    // the end may be the beginning of a stop
    size_t sure = waiting_.size();
    for (const std::string &stop : stops_) {
      for (size_t part = std::min(stop.size() - 1, waiting_.size()); part > 0; part--) {
        if (waiting_.compare(waiting_.size() - part, part, stop, 0, part) != 0) continue;
        sure = std::min(sure, waiting_.size() - part);
        break;
      }
    }
    return take(whole_characters(std::string_view(waiting_).substr(0, sure)));
  }
  std::string rest() { return stopped_ ? "" : take(waiting_.size()); }
  bool stopped() const { return stopped_; }

 private:
  std::string take(size_t bytes) {
    const std::string out = replace_broken(std::string_view(waiting_).substr(0, bytes));
    waiting_.erase(0, bytes);
    return out;
  }

  const std::vector<std::string> &stops_;
  std::string waiting_;
  bool stopped_ = false;
};

class Server {
 public:
  Server(Model &model, const Tokenizer &tokenizer, const Serving &serving)
      : model_(model), tokenizer_(tokenizer), serving_(serving), talk_(model, tokenizer, serving.shelf),
        started_(std::time(nullptr)) {}

  void handle(Client &client) {
    try {
      const std::optional<Request> request = receive(client);
      if (!request) return;
      const std::string &path = request->path;
      const bool post = request->method == "POST";
      if (path == "/health" && !post) {
        client.reply(200, "{\"status\": \"ok\"}");
      } else if (path == "/v1/models" && !post) {
        client.reply(200, "{\"object\": \"list\", \"data\": [{\"id\": " + quoted(serving_.name) +
                              ", \"object\": \"model\", \"created\": " + std::to_string(started_) +
                              ", \"owned_by\": \"rowhide\"}]}");
      } else if (path == "/v1/chat/completions" && post) {
        chat(client, wish_of(request->body, serving_.sampling));
      } else {
        throw Refusal{404, "there is only POST /v1/chat/completions, GET /v1/models and GET /health"};
      }
    } catch (const Refusal &refusal) {
      client.reply(refusal.code, error(refusal.reason, "invalid_request_error"));
    } catch (const std::exception &failure) {
      std::fprintf(stderr, "%s\n", failure.what());
      client.reply(500, error(failure.what(), "server_error"));
    }
  }

 private:
  static std::string error(const std::string &reason, const char *type) {
    return "{\"error\": {\"message\": " + quoted(replace_broken(reason)) + ", \"type\": \"" + type + "\"}}";
  }

  void chat(Client &client, const Wish &wish) {
    const std::vector<int> tokens = tokenizer_.conversation(wish.messages);
    const int size = static_cast<int>(std::min(tokens.size(), size_t{1} << 30));
    const std::scoped_lock turn(model_turn_);  // one answer after the other
    if (!client.waits()) return;
    const int room = model_.context() - size;
    if (room < 1) {
      refuse("the conversation has " + std::to_string(size) + " tokens, and there is only room for " +
             std::to_string(model_.context()) + "; --context gives it more");
    }
    try {
      model_.choose_by(wish.sampling);
    } catch (const std::runtime_error &reason) {
      refuse(reason.what());
    }

    const std::string head = "{\"id\": \"chatcmpl-" + std::to_string(++count_) +
                             "\", \"created\": " + std::to_string(std::time(nullptr)) +
                             ", \"model\": " + quoted(serving_.name) + ", \"object\": \"chat.completion";
    const auto part = [&](const std::string &delta, const std::string &reason) {
      return "data: " + head + ".chunk\", \"choices\": [{\"index\": 0, \"delta\": {" + delta +
             "}, \"finish_reason\": " + reason + "}]}\n\n";
    };
    std::string all;
    Pieces pieces(wish.stops);
    const auto out = [&](const std::string &text) {
      if (!wish.stream) {
        all += text;
        return client.waits();
      }
      return text.empty() ? client.waits() : client.send(part("\"content\": " + quoted(text), "null"));
    };
    if (wish.stream) {
      client.send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                  "Connection: close\r\n\r\n" + part("\"role\": \"assistant\", \"content\": \"\"", "null"));
    }
    Answer done;
    try {
      done = talk_.answer(tokens, wish.most > 0 ? std::min(wish.most, room) : room,
                          [&](const std::string &piece) {
                            const bool there = out(pieces.add(piece));
                            return there && !pieces.stopped();
                          });
    } catch (const std::exception &failure) {
      model_.forget();
      if (!wish.stream) throw;
      std::fprintf(stderr, "%s\n", failure.what());
      client.send("data: " + error(failure.what(), "server_error") + "\n\n");
      return;
    }
    out(pieces.rest());
    std::fprintf(stderr, "%d tokens known, %d read in %.0f ms, %d written, %.1f ms each\n", done.kept,
                 done.read, done.read_ms, done.written, done.write_ms / std::max(1, done.written));

    const std::string why = done.ended || pieces.stopped() ? "\"stop\"" : "\"length\"";
    const std::string usage = "\"usage\": {\"prompt_tokens\": " + std::to_string(size) +
                              ", \"completion_tokens\": " + std::to_string(done.written) +
                              ", \"total_tokens\": " + std::to_string(size + done.written) +
                              ", \"prompt_tokens_details\": {\"cached_tokens\": " +
                              std::to_string(done.kept) + "}}";
    if (!wish.stream) {
      client.reply(200, head + "\", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", "
                                "\"content\": " + quoted(all) + "}, \"finish_reason\": " + why + "}], " +
                            usage + "}");
    } else {
      client.send(part("", why));
      if (wish.usage) client.send("data: " + head + ".chunk\", \"choices\": [], " + usage + "}\n\n");
      client.send("data: [DONE]\n\n");
    }
    client.end();
    talk_.keep();
  }

  Model &model_;
  const Tokenizer &tokenizer_;
  const Serving &serving_;
  Talk talk_;
  std::time_t started_;
  std::mutex model_turn_;
  int count_ = 0;
};

}  // namespace

void serve(Model &model, const Tokenizer &tokenizer, const Serving &serving) {
  std::signal(SIGPIPE, SIG_IGN);  // a client that has gone is no reason to end
  const auto fail = [](const std::string &what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
  };
  const int door = socket(AF_INET, SOCK_STREAM, 0);
  if (door < 0) fail("no socket");
  const int yes = 1;
  setsockopt(door, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<uint16_t>(serving.port));
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(door, reinterpret_cast<const sockaddr *>(&address), sizeof(address)) != 0 ||
      listen(door, kMostClients) != 0) {
    fail("cannot use port " + std::to_string(serving.port));
  }
  socklen_t size = sizeof(address);
  getsockname(door, reinterpret_cast<sockaddr *>(&address), &size);
  std::fprintf(stderr, "ready at http://127.0.0.1:%d/v1\n", ntohs(address.sin_port));

  Server server(model, tokenizer, serving);
  std::atomic<int> clients = 0;
  while (true) {
    const int file = accept(door, nullptr, nullptr);
    if (file < 0) {
      if (errno == EINTR || errno == ECONNABORTED) continue;
      if (errno != EMFILE && errno != ENFILE) fail("no more connections");
      sleep(1);
      continue;
    }
    if (++clients > kMostClients) {
      Client(file).reply(503, "{\"error\": {\"message\": \"too many requests at once\"}}");
      clients--;
      continue;
    }
    std::thread([&server, &clients, file] {
      {
        Client client(file);
        server.handle(client);
      }
      clients--;
    }).detach();
  }
}

}  // namespace rowhide
