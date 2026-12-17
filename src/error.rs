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
