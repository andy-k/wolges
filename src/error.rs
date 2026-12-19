// Copyright (C) 2020-2026 Andy Kurnia.

pub struct MyError {
    s: String,
}

impl std::fmt::Display for MyError {
    #[inline(always)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(&self.s)
    }
}

impl std::fmt::Debug for MyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (self as &dyn std::fmt::Display).fmt(f)
    }
}

impl std::error::Error for MyError {}

#[inline(always)]
pub fn new(s: String) -> MyError {
    MyError { s }
}

pub type BoxAnyError = Box<dyn std::error::Error + Send + Sync>;
pub type Returns<T> = Result<T, BoxAnyError>;

// a program's error, which main shows by its message as MyError's
pub struct MainError(BoxAnyError);

impl std::fmt::Debug for MainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (&*self.0 as &dyn std::fmt::Display).fmt(f)
    }
}

impl<E: Into<BoxAnyError>> From<E> for MainError {
    #[inline(always)]
    fn from(e: E) -> Self {
        Self(e.into())
    }
}

pub type MainReturns = Result<(), MainError>;

// text in quotes, its control characters, quotes, and backslashes escaped
pub struct Quoted<S>(pub S);

impl<S: AsRef<str>> std::fmt::Display for Quoted<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        f.write_char('"')?;
        for c in self.0.as_ref().chars() {
            if c.is_control() || c == '"' || c == '\\' {
                write!(f, "{}", c.escape_debug())?;
            } else {
                f.write_char(c)?;
            }
        }
        f.write_char('"')
    }
}

// a word as sh reads it back: as it is when every byte is a letter, a digit,
// or one of _-./,:+@%=, else in double quotes, a backslash before each \, ",
// $, and `, every other character as it is, and a byte that is not UTF-8
// written $'\xhh' between the quoted runs; "" for no word at all
pub struct ShellWord<S>(pub S);

impl<S: AsRef<std::ffi::OsStr>> std::fmt::Display for ShellWord<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        let bytes = self.0.as_ref().as_encoded_bytes();
        if bytes.is_empty() {
            return f.write_str("\"\"");
        }
        let plain = |b: u8| b.is_ascii_alphanumeric() || b"_-./,:+@%=".contains(&b);
        if bytes.iter().all(|&b| plain(b)) {
            return bytes.iter().try_for_each(|&b| f.write_char(char::from(b)));
        }
        let mut quoted = false;
        for chunk in bytes.utf8_chunks() {
            for c in chunk.valid().chars() {
                if !quoted {
                    f.write_char('"')?;
                    quoted = true;
                }
                if matches!(c, '\\' | '"' | '$' | '`') {
                    f.write_char('\\')?;
                }
                f.write_char(c)?;
            }
            for b in chunk.invalid() {
                if quoted {
                    f.write_char('"')?;
                    quoted = false;
                }
                write!(f, "$'\\x{b:02x}'")?;
            }
        }
        if quoted {
            f.write_char('"')?;
        }
        Ok(())
    }
}

// the items, each shown as itself, with the separator between them
pub struct Joined<I>(pub I, pub &'static str);

impl<I: IntoIterator + Clone> std::fmt::Display for Joined<I>
where
    I::Item: std::fmt::Display,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut separator = "";
        for item in self.0.clone() {
            f.write_str(separator)?;
            item.fmt(f)?;
            separator = self.1;
        }
        Ok(())
    }
}

#[macro_export]
macro_rules! return_error {
    ($error: expr) => {
        return Err($crate::error::new($error).into())
    };
}

#[cfg(test)]
mod tests {
    use super::ShellWord;

    #[test]
    fn a_shell_word_is_quoted_only_where_sh_needs_it() {
        let shown = |word: &str| ShellWord(word).to_string();
        assert_eq!(shown("ann"), "ann");
        assert_eq!(shown("dir/a-1.txt"), "dir/a-1.txt");
        assert_eq!(shown(""), r#""""#);
        assert_eq!(shown("Ann Lee"), r#""Ann Lee""#);
        assert_eq!(shown("a'b"), r#""a'b""#);
        assert_eq!(shown(r#"\"$`"#), r#""\\\"\$\`""#);
        assert_eq!(shown("a\nb"), "\"a\nb\"");
        assert_eq!(shown("~x&#!"), r#""~x&#!""#);
    }

    // each name, pasted into bash, is given back byte for byte
    #[cfg(unix)]
    #[test]
    fn bash_reads_a_shell_word_back_whole() {
        use std::os::unix::ffi::OsStrExt;
        let names: [&[u8]; 14] = [
            b"a b",
            b"a'b",
            b"a\"b",
            b"a$b",
            b"a`b`",
            b"a\\b",
            b"a\xffb",
            b"\xc3",
            b"\xffa\xfe",
            b"a\nb\tc\x1b",
            b"-x",
            b"~x&#;|*?[a]{b,c}()<>!",
            b"trailing&",
            b"",
        ];
        for name in names {
            let word = ShellWord(std::ffi::OsStr::from_bytes(name)).to_string();
            let said = std::process::Command::new("bash")
                .arg("-c")
                .arg(format!("printf %s {word}"))
                .output()
                .unwrap();
            assert!(said.status.success(), "{word}");
            assert_eq!(said.stdout, name, "{word}");
        }
    }
}
