#include "common.hpp"
#pragma once

map<string,string> parse_args(int argc, char **argv);

template<typename T>
T parse_value(string arg) {
  std::stringstream ss(arg); T ret;
  ss>>ret;
  return ret;
}
template<typename T>
string format_value(T x) {
  std::stringstream ss;
  ss.precision(16);
  ss<<x;
  return ss.str();
}

template<>
inline string format_value(complex z) {
  std::stringstream ss;
  ss.precision(16);
  ss<<"["<<std::real(z)<<","<<std::imag(z)<<"]";
  return ss.str();  
}
template<>
inline string format_value(string x) {
  std::stringstream ss;
  ss<<"\"";
  ss<<x;
  ss<<"\"";
  return ss.str();  
}

template<>
inline string format_value(vec3 v) {
  std::stringstream ss;
  ss.precision(16);
  ss<<"["<<v.x()<<","<<v.y()<<","<<v.z()<<"]";
  return ss.str();  
}

template<>
inline string format_value(mat3 m) {
  std::stringstream ss;
  ss.precision(16);
  ss<<"[["<<m(0,0)<<","<<m(0,1)<<","<<m(0,2)<<"],";
  ss<<"["<<m(1,0)<<","<<m(1,1)<<","<<m(1,2)<<"],";
  ss<<"["<<m(2,0)<<","<<m(2,1)<<","<<m(2,2)<<"]]";
  return ss.str();  
}
template<>
inline string format_value(mat3c m) {
  std::stringstream ss;
  ss.precision(16);
  ss<<"[["<<format_value(m(0,0))<<","<<format_value(m(0,1))<<","<<format_value(m(0,2))<<"],";
  ss<<"["<<format_value(m(1,0))<<","<<format_value(m(1,1))<<","<<format_value(m(1,2))<<"],";
  ss<<"["<<format_value(m(2,0))<<","<<format_value(m(2,1))<<","<<format_value(m(2,2))<<"]]";
  return ss.str();  
}

template<typename T>
T parse_arg(map<string,string> arg_map,string key) {
  if (arg_map.count(key) > 0) {
    return parse_value<T>(arg_map[key]);
  } else {
    cout<<"# error: argument \""<<key<<"\" missing";
    assert(false);
    return T();
  }
}
template<typename T>
T parse_arg(map<string,string> arg_map,string key,T def) {
  if (arg_map.count(key) > 0) {
    return parse_value<T>(arg_map[key]);
  } else {
    return def;
  }
}
template<>
inline bool parse_arg(map<string,string> arg_map,string key) {
  if (arg_map.count(key) > 0) {
    return true;
  } else {
    return false;
  }  
}

template<typename T>
void parse_optional(map<string,string> arg_map,string key,T& t) {
  if (parse_arg<bool>(arg_map,key)) {
    t = parse_arg<T>(arg_map,key);
  }
}
template<typename T>
T parse_optional(map<string,string> arg_map,string key,T t0) {
  T t = t0;
  if (parse_arg<bool>(arg_map,key)) {
    t = parse_arg<T>(arg_map,key);
  }
  return t;
}


string plain_output(map<string,string> data);
string json_output(map<string,string> data);

template<typename T>
string format_vector(vector<T> xs) {
  if (xs.size() == 0) {
    return "[]";
  }
  std::stringstream ss;
  ss.precision(16);
  for (auto x : xs) {
    const auto s = format_value<T>(x);
    ss<<s<<",";   
  }
  string ret = ss.str();
  ret.pop_back();
  return "["+ret+"]";
}
