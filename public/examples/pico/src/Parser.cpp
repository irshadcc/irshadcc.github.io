// Source text -> tokens -> syntax tree. One function per grammar rule.
//
//   program   = { function }
//   function  = "fn" name "(" [ param { "," param } ] ")" [ "->" shape ] "{" { stmt } "}"
//   param     = name ":" shape
//   shape     = "[" [ integer { "," integer } ] "]"
//   stmt      = "let" name "=" expr ";" | "return" expr ";" | "print" "(" expr ")" ";"
//   expr      = term { ( "+" | "-" ) term }
//   term      = postfix { ( "*" | "@" ) postfix }
//   postfix   = primary { "'" }
//   primary   = literal | name | name "(" [ expr { "," expr } ] ")" | "(" expr ")"
//   literal   = [ "-" ] number | "[" literal { "," literal } "]"
#include "Ast.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include <cctype>

using namespace pico;
using llvm::StringRef;

namespace {

struct Token {
  enum Kind { Name, Number, Symbol, End };
  Kind kind = End;
  StringRef text; // a slice of the source
  mlir::Location loc;
};

//===----------------------------------------------------------------------===//
// Lexer
//===----------------------------------------------------------------------===//

class Lexer {
public:
  Lexer(StringRef source, StringRef filename, mlir::MLIRContext *context)
      : src(source), file(mlir::StringAttr::get(context, filename)) {}

  Token next() {
    skipBlanks();
    mlir::Location loc = mlir::FileLineColLoc::get(file, line, pos - lineStart + 1);
    if (pos == src.size())
      return {Token::End, "end of file", loc};
    size_t start = pos;
    Token::Kind kind;
    if (isalpha(peek()) || peek() == '_') {
      kind = Token::Name;
      while (isalnum(peek()) || peek() == '_')
        ++pos;
    } else if (isdigit(peek())) {
      kind = Token::Number;
      while (isdigit(peek()) || peek() == '.')
        ++pos;
    } else {
      kind = Token::Symbol;
      pos += src.substr(pos).starts_with("->") ? 2 : 1;
    }
    return {kind, src.slice(start, pos), loc};
  }

private:
  unsigned char peek() const { return pos < src.size() ? src[pos] : 0; }

  void skipBlanks() { // white space, and comments from # to the end of the line
    for (; pos < src.size(); ++pos) {
      if (src[pos] == '#')
        while (pos < src.size() && src[pos] != '\n')
          ++pos;
      if (!isspace(peek()))
        return;
      if (src[pos] == '\n') {
        ++line;
        lineStart = pos + 1;
      }
    }
  }

  StringRef src;
  mlir::StringAttr file;
  size_t pos = 0, lineStart = 0;
  unsigned line = 1;
};

//===----------------------------------------------------------------------===//
// Parser
//===----------------------------------------------------------------------===//

// Every parse function returns false (or null) once an error has been reported.
class Parser {
public:
  explicit Parser(Lexer lexer) : lexer(lexer), tok(this->lexer.next()) {}

  bool parseProgram(Program &program) {
    while (tok.kind != Token::End)
      if (!parseFunction(program))
        return false;
    return true;
  }

private:
  bool is(StringRef text) const { return tok.kind != Token::End && tok.text == text; }
  void advance() { tok = lexer.next(); }

  bool accept(StringRef text) { // consume the token if it is `text`
    if (!is(text))
      return false;
    advance();
    return true;
  }

  bool error(const llvm::Twine &message) {
    mlir::emitError(tok.loc) << message;
    return false;
  }

  bool expect(StringRef text) {
    return accept(text) || error("expected '" + text + "' but found '" + tok.text + "'");
  }

  bool parseName(std::string &name) {
    static const StringRef keywords[] = {"fn", "let", "return", "print"};
    if (tok.kind != Token::Name || llvm::is_contained(keywords, tok.text))
      return error("expected a name but found '" + tok.text + "'");
    name = tok.text.str();
    advance();
    return true;
  }

  bool parseShape(Shape &shape) {
    if (!expect("["))
      return false;
    while (!is("]")) {
      int64_t size;
      if (tok.text.getAsInteger(10, size) || size < 1)
        return error("expected a positive size but found '" + tok.text + "'");
      shape.push_back(size);
      advance();
      if (!accept(","))
        break;
    }
    return expect("]");
  }

  bool parseFunction(Program &program) {
    if (!expect("fn"))
      return false;
    Function fn{"", tok.loc, {}, std::nullopt, {}};
    if (!parseName(fn.name) || !expect("("))
      return false;
    while (!is(")")) {
      Param param{"", {}, tok.loc};
      if (!parseName(param.name) || !expect(":") || !parseShape(param.shape))
        return false;
      fn.params.push_back(std::move(param));
      if (!accept(","))
        break;
    }
    if (!expect(")"))
      return false;
    if (accept("->"))
      if (!parseShape(fn.result.emplace()))
        return false;
    if (!expect("{"))
      return false;
    while (!is("}"))
      if (!parseStmt(fn.body))
        return false;
    advance();
    program.push_back(std::move(fn));
    return true;
  }

  bool parseStmt(std::vector<Stmt> &body) {
    Stmt stmt{Stmt::Let, tok.loc, "", nullptr};
    if (accept("let")) {
      if (!parseName(stmt.name) || !expect("=") || !(stmt.value = parseExpr()))
        return false;
    } else if (accept("return")) {
      stmt.kind = Stmt::Return;
      if (!(stmt.value = parseExpr()))
        return false;
    } else if (accept("print")) {
      stmt.kind = Stmt::Print;
      if (!expect("(") || !(stmt.value = parseExpr()) || !expect(")"))
        return false;
    } else {
      return error("expected 'let', 'return' or 'print' but found '" + tok.text + "'");
    }
    body.push_back(std::move(stmt));
    return expect(";");
  }

  ExprPtr make(Expr::Kind kind, mlir::Location loc) {
    return ExprPtr(new Expr{kind, loc, "", 0, {}, {}, {}});
  }

  ExprPtr parseExpr() { return parseBinary("+-", [this] { return parseTerm(); }); }
  ExprPtr parseTerm() { return parseBinary("*@", [this] { return parsePostfix(); }); }

  // operand { op operand }, grouping to the left: a - b - c is (a - b) - c.
  template <typename Fn> ExprPtr parseBinary(StringRef ops, Fn parseOperand) {
    ExprPtr lhs = parseOperand();
    while (lhs && tok.kind == Token::Symbol && ops.contains(tok.text)) {
      ExprPtr node = make(Expr::Binary, tok.loc);
      node->op = tok.text[0];
      advance();
      ExprPtr rhs = parseOperand();
      if (!rhs)
        return nullptr;
      node->args.push_back(std::move(lhs));
      node->args.push_back(std::move(rhs));
      lhs = std::move(node);
    }
    return lhs;
  }

  ExprPtr parsePostfix() {
    ExprPtr expr = parsePrimary();
    while (expr && is("'")) {
      ExprPtr node = make(Expr::Transpose, tok.loc);
      advance();
      node->args.push_back(std::move(expr));
      expr = std::move(node);
    }
    return expr;
  }

  ExprPtr parsePrimary() {
    if (tok.kind == Token::Number || is("-") || is("[")) {
      ExprPtr node = make(Expr::Literal, tok.loc);
      return parseLiteral(node->shape, node->values) ? std::move(node) : nullptr;
    }
    if (accept("(")) {
      ExprPtr inner = parseExpr();
      return inner && expect(")") ? std::move(inner) : nullptr;
    }
    ExprPtr node = make(Expr::Variable, tok.loc);
    if (!parseName(node->name))
      return nullptr;
    if (!accept("("))
      return node;
    node->kind = Expr::Call;
    while (!is(")")) {
      ExprPtr arg = parseExpr();
      if (!arg)
        return nullptr;
      node->args.push_back(std::move(arg));
      if (!accept(","))
        break;
    }
    return expect(")") ? std::move(node) : nullptr;
  }

  // Appends the elements to `values`; `shape` is the shape of this literal alone.
  bool parseLiteral(Shape &shape, std::vector<float> &values) {
    if (!accept("[")) {
      bool negative = accept("-");
      double x;
      if (tok.kind != Token::Number || tok.text.getAsDouble(x))
        return error("expected a number but found '" + tok.text + "'");
      values.push_back(negative ? -x : x);
      advance();
      return true;
    }
    int64_t count = 0;
    Shape first;
    do {
      mlir::Location loc = tok.loc;
      Shape item;
      if (!parseLiteral(item, values))
        return false;
      if (count++ == 0)
        first = item;
      else if (item != first)
        return mlir::emitError(loc, "this row's shape differs from the first row's"), false;
    } while (accept(","));
    shape.push_back(count);
    shape.insert(shape.end(), first.begin(), first.end());
    return expect("]");
  }

  Lexer lexer;
  Token tok; // the one token of lookahead
};

} // namespace

std::optional<Program> pico::parse(StringRef source, StringRef filename,
                                   mlir::MLIRContext *context) {
  Program program;
  if (!Parser(Lexer(source, filename, context)).parseProgram(program))
    return std::nullopt;
  return program;
}
