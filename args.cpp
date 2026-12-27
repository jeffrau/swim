#include "args.hpp"

map<string,string> parse_args(int argc, char **argv) {
  map<string,string> arg_map;

  vector<string> args(argc);
  for (int iarg = 0; iarg < argc; iarg++) {
    args[iarg] = argv[iarg];
  }

  for (int iarg = 0; iarg < argc; iarg++) {
    string arg = args[iarg];    
    if (arg[0] == '-') {
      arg.erase(0,1);
      if (iarg == argc-1) {
        arg_map[arg] = "true";
      } else if (args[iarg+1][0] == '-') {
	if (isdigit(args[iarg+1][1])) {
	  arg_map[arg] = args[iarg+1];
	} else {
	  arg_map[arg] = "true";
	}
      } else if (args[iarg+1][0] != '-') {
        arg_map[arg] = args[iarg+1];
        iarg++;
      }
    }
  }  
  return arg_map;
}

string json_output(map<string,string> data) {  
  std::stringstream ss;
  ss.precision(16);
  for (auto p : data) {
    const auto key   = p.first;
    const auto value = p.second;
    ss<<"\"";
    ss<<key;
    ss<<"\"";
    ss<<":";
    ss<<value; 
    ss<<",";
  }
  string ret = ss.str();
  ret.pop_back();
  return "{"+ret+"}";  
}
string plain_output(map<string,string> data) {  
  std::stringstream ss;
  ss.precision(16);
  for (auto p : data) {
    const auto key   = p.first;
    const auto value = p.second;
    ss<<key<<": ";
    ss<<value<<std::endl;
  }
  string ret = ss.str();
  return ret; 
}
